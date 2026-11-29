# Recover from a nudge

November 29, 2026 · [Open the browser exercise](index.html) · [Physical AI field guide](../../../../index.html#coursework)

## Learning task and tool

Predict which of two runs can place a previously grasped block over the tray after an unexpected displacement. Use the next command and the release tolerance to explain the result.

This run uses the authored JavaScript simulation dated November 29, 2026. [Model and chart source](lab.js) · [Exercise and controls](index.html) · [Styles](lab.css). It runs by opening the HTML file or serving the directory as static files. Its horizontal displacement model and deterministic data are local to this exercise. The controller design draws on the treatment of feedforward and measured position error in Lynch and Park’s [Modern Robotics, §11.3](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-3-motion-control-with-velocity-inputs-part-2-of-3/).

## Reproduce the input

1. Open the exercise. Both blocks begin at 0 cm. The shared reference positions at ticks 0 through 8 are 0, 2, 4, 6, 8, 10, 12, 12 and 12 cm.
2. Leave the push at +4 cm and feedback gain at 0.5. The page opens at tick 3, immediately after the push. Both block centers read 10 cm against a plan of 6 cm.
3. Advance one tick. The open-loop arm advances 2 cm. The feedback arm commands 2 + 0.5 × (6 − 10) = 0 cm. Its block stays at 10 cm while the plan catches up by 2 cm.
4. Choose “Feedback only” and check the prediction. The release criterion is a maximum absolute error of 0.5 cm at tick 8. Inspect “Read the plotted values” for the complete trace.
5. Repeat with a gain of 0.25 and the same push. The final feedback error is about 0.949 cm. Both runs miss the deadline.

The update adds the commanded horizontal displacement to the preceding center. Only the transition from tick 2 to tick 3 adds the selected push. Feedback is the gain times the preceding signed position error. Once the push has occurred, every remaining update multiplies the signed error by one minus the gain.

## Agent observations

The following centers in centimeters were read from the rendered browser table. Google Chrome 158.0.8127.88 ran the saved exercise with Playwright Core 1.65.1.

| Tick | Plan | Open loop | With feedback |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 2 | 2 | 2 |
| 2 | 4 | 4 | 4 |
| 3 | 6 | 10 | 10 |
| 4 | 8 | 12 | 10 |
| 5 | 10 | 14 | 11 |
| 6 | 12 | 16 | 12.5 |
| 7 | 12 | 16 | 12.25 |
| 8 | 12 | 16 | 12.125 |

Across 45 supported push and gain combinations, the browser’s final feedback position matched the model’s closed-form position to the displayed precision. The browser also checked the release prediction, an incorrect answer, the tick step, the table, layouts at 360, 768 and 1280 pixels, and the return link. The default case reached the edge of the allowed interval at tick 6 and finished 0.125 cm from center at tick 8.

The simulation covers an ideal one-axis transport segment. Grasp acquisition, obstacles, motor limits, sensor delays and the block’s motion after release are outside the exercise. No physical robot or learned policy ran.

## Learner feedback

Pending. Which helped you predict the slower controller’s result at the release deadline, the two block positions, the trace, or the per-tick command calculation?
