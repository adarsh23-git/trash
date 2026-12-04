# Lesson 03: Learning by Gradient Descent

Goal: understand how a model LEARNS. In Lessons 1 and 2 you got probabilities by counting.
A neural network cannot count its way to an answer. It starts with random numbers and
improves them step by step. This lesson shows that loop on the smallest model possible.

## The setup
A model with ONE parameter `w`. It predicts `prediction = w * x`.
Data: x = [1, 2, 3, 4], y = [3, 6, 9, 12]. The true answer is w = 3.

## Concepts (brief)

**1. Parameter.** A number the model is allowed to change to fit the data.
GPT models are millions of these. `w` here is a parameter.

**2. Loss.** One number measuring how wrong the model is. Here, mean squared error:
```
loss(w) = mean( (w*x - y)^2 )
```
At w = 0 the loss is 67.5. At w = 3 it is 0. Learning means making the loss small.

**3. Gradient (slope).** How much the loss changes if you nudge `w` up a little.
- gradient > 0: loss goes UP as w goes up, so w should go DOWN.
- gradient < 0: loss goes DOWN as w goes up, so w should go UP.
For our loss the gradient is (derivation from calculus, given to you):
```
d loss / d w = mean( 2 * (w*x - y) * x )
```
At w = 0 it is -45. Negative, so increase w. Correct.

**4. Gradient descent.** Repeat: compute the gradient, then take a small step AGAINST it.
```
w = w - learning_rate * gradient
```

**5. Learning rate (lr).** The step size.
- Too small: learning is painfully slow.
- Good: loss falls smoothly.
- Too big: you overshoot the minimum, bounce further each time, and the loss EXPLODES.
For this problem lr = 0.2 explodes. You will see it yourself in TODO 7.

**6. Step.** One cycle of: predict, compute loss, compute gradient, update. Training is
thousands of steps.

**7. Autograd.** Deriving gradients by hand is impossible for a transformer. PyTorch records
every operation on a tensor with `requires_grad=True`, and `loss.backward()` computes ALL
gradients automatically, stored in `w.grad`. The pattern you will use in every later lesson:
```
loss = ...                   # forward: compute the loss
w.grad = None                # clear the old gradient (it ACCUMULATES otherwise)
loss.backward()              # backward: fill in w.grad
with torch.no_grad():        # update without recording it as part of the math
    w -= lr * w.grad
```
Manual gradient and autograd must agree. TODO 5 checks that.

## Exercise
Open `lesson03_exercise.py`. Seven TODOs:
- Part 1 (plain Python): loss, gradient, the training loop, and a learning-rate experiment.
- Part 2 (PyTorch): get the same gradient with autograd, then fit a line `y = w*x + b` with TWO parameters.

## Questions (answer in chat, short is fine)
1. At some `w` the gradient is +8. Should `w` go up or down, and why?
2. In the update `w = w - lr * gradient`, why is there a MINUS sign?
3. What happens if the learning rate is too small? Too large?
4. Why must we clear `w.grad` before each `loss.backward()`?
5. What does a loss of exactly 0 tell you here, and would you expect that on real text?
6. Bonus: what is the difference between a PARAMETER (like `w`) and the DATA (`x`, `y`)? Which one changes during training?