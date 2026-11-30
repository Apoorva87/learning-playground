# Put the blue block in the tray

## Learner request

> I want to learn about models for Physical AI and all components that runtogether. Lets start a new learning spree. Create a very high level plan first..what are the major components we need to learn..lets see which areas i want to explore or need more depth..once the plan is ready kick off sub-agents and then prepare detailed coursework for visual understanding using the kind of tools. All our communication and my feedback should be based on HTML..i should be able to see the progrss of our task on that HTML. I should be able to comments on sections to steer you for more depth or skiping it. Lets start with that main pagef

## Shared case

A tabletop robot arm observes a blue block and receives the instruction “put the blue block in the tray.” Trace sensing, state estimation, prediction, decision, control and the next observation. Explain where data collection, training, simulation and evaluation enter the process. Learners can begin at any section.

Each starter lab takes a different slice of this case. Their inputs are illustrative and local to the exercise. A policy decoder, a camera geometry example and a one-axis controller do not form a measured end-to-end robot rollout. The later [closed-loop simulation](runs/sim-closed-loop/notes.md) runs grasp, carry and release together in MuJoCo, with a floating gripper and a hand-written controller. The lab notes record which software ran and where each value came from.

## Desired outcome

Describe the inputs and outputs of the major components, distinguish a model that predicts from a policy that acts, and explain how the physical result feeds the next decision. Use the HTML learning map to select depth, ask a question, or skip a section. Detailed follow-on lessons should start from these directions.

[Learning map and feedback](../../index.html#map)

## Illustrated revision

The learner asked for a connected, paged story, substantially more interactive visuals and dedicated architecture lessons on computationally intensive models, including generative perception, planning and failure monitoring. Use the same block-to-tray story as context. Preserve separate model inputs and results so an illustrative scenario never appears to be a joint hardware rollout. See the [playable reading sequence](../../course/body.html?step=0) and [model study records](../../README.md#illustrated-model-studies).

## Connected story revision

The learner asked for “a well connected story..going from 1 lesson to next..so the reader can understand.” The reading route now follows one attempt in time order, grouped into three acts. Every chapter receives a concrete result from the previous one and hands one on: observations, a located scene, a first command, a feasible plan, a timed reference, a belief, a prediction and its surprise, an alarm, a scored outcome and a retrained policy. One canonical scene (`course/scene.js`) fixes the arm, frames and positions for every chapter.
