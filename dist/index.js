import { numpy, tree } from "@jax-js/jax";

//#region src/combine.ts
/** Applies a list of chainable update transformations. */
function chain(...transforms) {
	const initFns = transforms.map((t) => t.init);
	const updateFns = transforms.map((t) => t.update);
	return {
		init(params) {
			const states = initFns.map((fn) => fn(tree.ref(params)));
			tree.dispose(params);
			return states;
		},
		update(updates, state, params) {
			state = state;
			if (updateFns.length !== state.length) throw new Error(`Expected ${updateFns.length} states, got ${state.length}. Make sure you called init first!`);
			const newState = [];
			for (let i = 0; i < updateFns.length; i++) {
				let newS;
				[updates, newS] = updateFns[i](updates, state[i], params ? tree.ref(params) : void 0);
				newState.push(newS);
			}
			tree.dispose(params);
			return [updates, newState];
		}
	};
}

//#endregion
//#region src/base.ts
/** Simplest possible state for a transformation. */
function initEmptyState(params) {
	tree.dispose(params);
	return [];
}
/** Stateless identity transformation that leaves input gradients untouched. */
function identity() {
	return {
		init: initEmptyState,
		update(updates, state, params) {
			tree.dispose(params);
			return [updates, state];
		}
	};
}
/** Stateless transformation that maps input gradients to zero. */
function setToZero() {
	return {
		init: initEmptyState,
		update(updates, state, params) {
			tree.dispose(params);
			const zeros = tree.map((g) => numpy.zerosLike(g), updates);
			return [zeros, state];
		}
	};
}
/**
* Applies an update to the corresponding parameters.
*
* This function is provided for convenience, as it just adds the updates to the
* parameters directly. You can get updates from a `GradientTransformation`.
*/
function applyUpdates(params, updates) {
	return tree.map((p, u) => p.add(u), params, updates);
}

//#endregion
//#region src/treeUtils.ts
function treeZerosLike(tr, dtype) {
	return tree.map((x) => numpy.zerosLike(x, dtype), tr);
}
function ipow(a, order) {
	if (!Number.isInteger(order) || order <= 0) throw new Error("Order must be a positive integer");
	let result = a.ref;
	for (let i = 1; i < order; i++) result = result.mul(a.ref);
	a.dispose();
	return result;
}
function treeUpdateMoment(updates, moments, decay, order) {
	return tree.map((g, t) => ipow(g, order).mul(1 - decay).add(t.mul(decay)), updates, moments);
}
/** Performs bias correction, dividing by 1-decay^count. */
function treeBiasCorrection(moments, decay, count) {
	const correction = 1 / (1 - Math.pow(decay, count.item()));
	return tree.map((t) => t.mul(correction), moments);
}

//#endregion
//#region src/transform.ts
function u32(x) {
	return numpy.array(x, { dtype: numpy.uint32 });
}
function scaleByAdam({ b1 = .9, b2 = .999, eps = 1e-8, epsRoot = 0, nesterov = false } = {}) {
	return {
		init(params) {
			const mu = treeZerosLike(tree.ref(params));
			const nu = treeZerosLike(params);
			return {
				count: u32(0),
				mu,
				nu
			};
		},
		update(updates, state, params) {
			tree.dispose(params);
			let { count, mu, nu } = state;
			mu = treeUpdateMoment(tree.ref(updates), mu, b1, 1);
			nu = treeUpdateMoment(tree.ref(updates), nu, b2, 2);
			count = count.add(1);
			let muHat;
			if (nesterov) muHat = tree.map((m, g) => m.mul(b1).add(g.mul(1 - b1)), treeBiasCorrection(tree.ref(mu), b1, count.ref.add(1)), treeBiasCorrection(tree.ref(updates), b1, count.ref));
			else muHat = treeBiasCorrection(tree.ref(mu), b1, count.ref);
			const nuHat = treeBiasCorrection(tree.ref(nu), b2, count.ref);
			tree.dispose(updates);
			updates = tree.map((m, v) => m.div(numpy.sqrt(v.add(epsRoot)).add(eps)), muHat, nuHat);
			return [updates, {
				count,
				mu,
				nu
			}];
		}
	};
}
/** Scale by a constant step size. */
function scale(stepSize) {
	return {
		init: initEmptyState,
		update(updates, state, params) {
			tree.dispose(params);
			updates = tree.map((g) => g.mul(stepSize), updates);
			return [updates, state];
		}
	};
}
/** Scale updates using a custom schedule for the step size. */
function scaleBySchedule(stepSizeFn) {
	return {
		init(params) {
			tree.dispose(params);
			return { count: u32(0) };
		},
		update(updates, state, params) {
			tree.dispose(params);
			const { count } = state;
			const countInt = count.item();
			const stepSize = stepSizeFn(countInt);
			updates = tree.map((g) => g.mul(stepSize), updates);
			return [updates, { count: u32(countInt + 1) }];
		}
	};
}
/** Scale by the (negative) learning rate (either as scalar or as schedule). */
function scaleByLearningRate(learningRate, flipSign = true) {
	if (learningRate === void 0) return identity();
	const m = flipSign ? -1 : 1;
	if (typeof learningRate === "function") return scaleBySchedule((count) => m * learningRate(count));
	return scale(m * learningRate);
}

//#endregion
//#region src/alias.ts
/** Stochastic gradient descent. */
function sgd(learningRate) {
	return scaleByLearningRate(learningRate);
}
/** The Adam optimizer. */
function adam(learningRate, opts) {
	return chain(scaleByAdam(opts), scaleByLearningRate(learningRate));
}

//#endregion
//#region src/losses.ts
function checkSameShape(a, b) {
	if (a.shape.length !== b.shape.length || a.shape.some((dim, i) => dim !== b.shape[i])) throw new Error(`Shape mismatch: ${JSON.stringify(a.shape)} vs ${JSON.stringify(b.shape)}`);
}
/**
* Calculates squared error for a set of predictions.
*
* Mean squared error can be computed as `squaredError(a, b).mean()`.
*/
function squaredError(predictions, targets) {
	if (targets) {
		checkSameShape(predictions, targets);
		const delta = predictions.sub(targets);
		return delta.ref.mul(delta);
	} else return predictions.ref.mul(predictions);
}
/**
* Calculates the L2 loss for a set of predictions.
*
* This is equivalent to 0.5 * squared error, where the constant is standard
* from "Pattern Recognition and Machine Learning" by Bishop.
*/
function l2Loss(predictions, targets) {
	return squaredError(predictions, targets).mul(.5);
}

//#endregion
export { adam, applyUpdates, identity, l2Loss, scaleByAdam, setToZero, sgd, squaredError };