# LinkedIn caption (attach results/linkedin.mp4)

One of these robots is moving backwards in time.

A or B? Lock in your guess before the reveal. 👇

I gave 3 AI models the same test on 98 robot episodes. A coin flip gets 50%.

ResNet-50 (2015, images): 46%
DINOv2 (2023, images): 59%
V-JEPA 2 (2025, Meta's video model): 61%

So the video model wins?

Not so fast. The top two are about 1 point apart before rounding, well inside the error bars.

Now the part a backend engineer cares about. Time to handle each new live frame on my M1 laptop:

ResNet-50: 12 ms
DINOv2: 115 ms
V-JEPA 2: 1,080 ms

Same ballpark accuracy. 9x the wait.

Why? Image models can reuse the frames they've already processed. V-JEPA 2 has to redo the whole window every time.

And I almost published something false. My first robustness test said V-JEPA 2 was the steadiest when half the frame was blocked. Then I found my own bug. After the fix, it was the least steady of the three.

The boring baseline and the bug hunt taught me more than the fancy model did.

Small study: one dataset, one laptop, frozen models with a small classifier on top. Code and raw numbers are in the comments.

Did you guess A or B? And would you ship the 1,080 ms model?

#MachineLearning #ComputerVision #Robotics

---

# First comment

Repo: https://github.com/h1rshh/jepa-to-cnn
Clips: DROID dataset (Khazatsky et al., 2024), CC BY 4.0, cropped, sped up and reversed.
