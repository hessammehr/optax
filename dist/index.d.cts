import { JsTree, numpy } from "@jax-js/jax";

//#region src/base.d.ts
/** The internal state of the optimizer, varies in shape. */
type OptState = JsTree<numpy.Array>;
/**
 * A pair of pure functions implementing a gradient transformation.
 *
 * Optimizers are implemented with this interface. They do not contain any
 * internal state. The "optimizer state" `OptState` is initialized, then passed
 * into each update call, which returns a new state.
 *
 * Gradients are transformed during the update call, and they should have the
 * same PyTree shape as the parameters.
 */
interface GradientTransformation {
  init<Params extends JsTree<numpy.Array>>(params: Params): OptState;
  update<Params extends JsTree<numpy.Array>>(updates: Params, state: OptState, params?: Params): [Params, OptState];
}
/** @inline */
type Schedule = (count: number) => number;
/** @inline */
type ScalarOrSchedule = number | Schedule;
/** Simplest possible state for a transformation. */

/** Stateless identity transformation that leaves input gradients untouched. */
declare function identity(): GradientTransformation;
/** Stateless transformation that maps input gradients to zero. */
declare function setToZero(): GradientTransformation;
/**
 * Applies an update to the corresponding parameters.
 *
 * This function is provided for convenience, as it just adds the updates to the
 * parameters directly. You can get updates from a `GradientTransformation`.
 */
declare function applyUpdates<Params extends JsTree<numpy.Array>>(params: Params, updates: Params): Params;
//#endregion
//#region src/transform.d.ts
type ScaleByAdamOptions = {
  b1?: number;
  b2?: number;
  eps?: number;
  epsRoot?: number;
  nesterov?: boolean;
};
declare function scaleByAdam({
  b1,
  b2,
  eps,
  epsRoot,
  nesterov
}?: ScaleByAdamOptions): GradientTransformation;
/** Scale by a constant step size. */
//#endregion
//#region src/alias.d.ts
/** Stochastic gradient descent. */
declare function sgd(learningRate: ScalarOrSchedule): GradientTransformation;
/** The Adam optimizer. */
declare function adam(learningRate: ScalarOrSchedule, opts?: ScaleByAdamOptions): GradientTransformation;
//#endregion
//#region src/losses.d.ts
/**
 * Calculates squared error for a set of predictions.
 *
 * Mean squared error can be computed as `squaredError(a, b).mean()`.
 */
declare function squaredError(predictions: numpy.Array, targets?: numpy.Array): numpy.Array;
/**
 * Calculates the L2 loss for a set of predictions.
 *
 * This is equivalent to 0.5 * squared error, where the constant is standard
 * from "Pattern Recognition and Machine Learning" by Bishop.
 */
declare function l2Loss(predictions: numpy.Array, targets?: numpy.Array): numpy.Array;
//#endregion
export { type GradientTransformation, type OptState, type ScaleByAdamOptions, adam, applyUpdates, identity, l2Loss, scaleByAdam, setToZero, sgd, squaredError };