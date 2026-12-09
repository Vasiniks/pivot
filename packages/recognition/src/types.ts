/*
 * Observation model shared by the vision front end and the decoder.
 *
 * Frame of reference: the "view frame". Its axes are the cube axes nearest to
 * the camera's up and toward-camera directions, snapped from the estimated
 * pose. Facelet indices in an observation use the cube-engine layout in that
 * frame (U = face pointing most upward in the image, F = face pointing most
 * toward the camera). Because a CubeState also carries orientation (whole-cube
 * rotations move stickers), an observed facelet index can be compared to a
 * hypothesis state directly, and a physical whole-cube rotation shows up as
 * the x/y/z move that keeps hypotheses consistent with what is seen.
 */

export interface FrameObservation {
  /** Session time of the frame (ms), from the frame's capture/presentation time. */
  t: number
  /** Observed facelet indices (0..53) in the view frame. */
  facelets: Uint8Array
  /** Colour likelihoods, 6 per observed facelet (colour ids 0..5), each row summing to 1. */
  probs: Float32Array
  /**
   * Overall reliability of the frame's observations (0..1): low while a layer
   * is mid-turn, blurred or heavily occluded. Scales the frame's evidence.
   */
  quality: number
  /**
   * Probability (0..1) that the whole cube is rotating in this frame, from the
   * pose tracker (large change in estimated pose with the sticker lattice
   * intact). Optional; absent means no pose evidence.
   */
  rotationMotion?: number
}

export const NUM_COLORS = 6
