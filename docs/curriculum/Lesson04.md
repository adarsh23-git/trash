# Lesson 04: Softmax and Cross-Entropy

Goal: understand the two functions at the very end of every language model.
A neural network does not output probabilities directly. It outputs raw scores, and softmax
turns them into probabilities. Cross-entropy then scores those probabilities against the truth.
You have already used the result in Lesson 01 (`-log(p)`). Now you learn where it comes from.

## The problem
In Lesson 01 the probabilities came from counting, so they were automatically positive and
summed to 1. A neural network computes arbitrary numbers (positive, negative, huge). We need a
reliable way to turn ANY list of numbers into a valid probability distribution.

## Concepts (brief)

**1. Logits.** The raw scores a model outputs, one per vocabulary token. Any real numbers.
Higher means "more likely". For a 34-token vocabulary, one prediction is 34 logits.

**2. Softmax.** Turns logits into probabilities:
```
softmax(z)_i = exp(z_i) / sum_j exp(z_j)
```
Worked example, logits `[2.0, 1.0, 0.1]`:
```
exp          = [7.389, 2.718, 1.105]      (always positive)
sum          = 11.213
probabilities = [0.659, 0.242, 0.099]     (sum to 1)
```
Why `exp`? It makes every value positive, it keeps the order (bigger logit, bigger probability),
and it has a clean derivative (you will see this in the gradient below).

**3. Numerical stability.** `exp(1000)` overflows to infinity, and `inf / inf` is `nan`.
Fix: subtract the largest logit first. `softmax(z) == softmax(z - max(z))` because the common
factor cancels, and now the biggest exponent is `exp(0) = 1`. Every real implementation does this.

**4. Temperature.** Divide the logits by `T` before softmax.
`T < 1` sharpens (more confident), `T > 1` flattens (more random), `T -> 0` always picks the
top token. This is the "temperature" setting you see in chatbots. We use it in Lesson 12.

**5. Cross-entropy loss.** If the true next token is `t`, the loss for one prediction is
```
loss = -log( softmax(logits)[t] )
```
That is exactly the `-log(p)` from Lesson 01. For a batch, average over all predictions.
- Model gives the true token probability 1.0: loss 0.
- Model gives it 0.24: loss 1.417.
- Uniform guess over V tokens: loss `log(V)`.

**6. The beautiful gradient.** The gradient of the loss with respect to the logits is
```
softmax(logits) - one_hot(true token)         (divided by N for a batch of N)
```
Read it: for the true token the gradient is `p - 1` (negative, so its logit goes UP). For every
other token it is `p` (positive, so its logit goes DOWN, more so when the model wrongly gave it
high probability). This is why training works so smoothly. It always sums to 0.

**7. Perplexity.** `exp(loss)`. "The model is as unsure as choosing among this many equally
likely tokens." Your Lesson 01 loss of 2.651 is a perplexity of about 14, against 34 for a pure guess.

**8. In PyTorch.** `F.cross_entropy(logits, targets)` takes RAW LOGITS and integer targets, and
does softmax inside (stably). A very common bug is applying softmax yourself first and then
passing probabilities to it.

## Exercise
Open `lesson04_exercise.py`. Six TODOs: naive softmax, stable softmax, cross-entropy,
the manual gradient (checked against autograd), temperature softmax, and perplexity.

## Questions (answer in chat, short is fine)
1. Logits are `[3.0, 3.0, 3.0]`. What does softmax give, and why?
2. Why do we subtract the max before `exp`, and does it change the result?
3. The model gives the true token probability 0.01. Roughly what is the cross-entropy loss, and is that bigger or smaller than for probability 0.5?
4. In the gradient `softmax - one_hot`, what is the sign for the true token and for a wrong token, and what does each sign do to that logit?
5. Why must you NOT apply softmax before calling `F.cross_entropy`?
6. A model has loss `log(65)` on 65 tokens. What is its perplexity, and what does that mean in words?