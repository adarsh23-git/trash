"""Lesson 03 exercise: gradient descent, by hand and with autograd.

Fill in every TODO, then run:
    python lesson03_exercise.py
"""
import torch

XS = [1.0, 2.0, 3.0, 4.0]
YS = [3.0, 6.0, 9.0, 12.0]  # true relationship: y = 3 * x


# ---- Part 1: plain Python --------------------------------------------------
def loss(w, xs, ys):
    """Mean squared error of the model  prediction = w * x.
    mean over all data points of (w*x - y) ** 2"""
    predictions=[w * x for x in xs]
    mean_squared_error=sum((pred - y) ** 2 for pred, y in zip(predictions, ys)) / len(xs)
    return mean_squared_error


def gradient(w, xs, ys):
    """d loss / d w  =  mean( 2 * (w*x - y) * x )   (formula from the lesson)."""
    gradients=(2*(w*x-y)*x for x,y in zip(xs,ys))
    mean_gradient=sum(gradients)/len(xs)
    return mean_gradient


def train_manual(xs, ys, lr, steps):
    """Start at w = 0.0. Repeat `steps` times:  w = w - lr * gradient(w).
    Return the final w."""
    w=0.0
    for _ in range(steps):
        grad=gradient(w,xs,ys)
        w=w-lr*grad
    return w


def final_loss(lr, steps=50):
    """Train with the given learning rate and return the loss at the end."""
    w=train_manual(XS,YS,lr,steps)
    return loss(w,XS,YS)


# ---- Part 2: PyTorch autograd ----------------------------------------------
def autograd_gradient(w_value, xs, ys):
    """Return d loss / d w at w = w_value, computed by PyTorch (a Python float).
    Steps: w = torch.tensor(w_value, requires_grad=True); build x and y tensors;
    loss = ((w * x - y) ** 2).mean(); loss.backward(); return w.grad.item()"""
    w=torch.tensor(w_value,requires_grad=True)
    x=torch.tensor(xs)
    y=torch.tensor(ys)
    loss_value=((w*x-y)**2).mean()
    loss_value.backward()
    return w.grad.item()


def fit_line(xs, ys, lr, steps):
    """Fit  prediction = w * x + b  with autograd. Start with w = 0.0 and b = 0.0, both
    tensors with requires_grad=True. Each step:
        1. prediction and mean squared error loss
        2. clear old gradients (set w.grad = None and b.grad = None)
        3. loss.backward()
        4. inside `with torch.no_grad():` update  w -= lr * w.grad  and  b -= lr * b.grad
    Return (w.item(), b.item())."""
    w=torch.tensor(0.0,requires_grad=True)
    b=torch.tensor(0.0,requires_grad=True)
    x=torch.tensor(xs)
    y=torch.tensor(ys)
    for _ in range(steps):
        prediction=w*x+b
        loss_value=((prediction-y)**2).mean()
        w.grad=None
        b.grad=None
        loss_value.backward()
        with torch.no_grad():
            w-=lr*w.grad
            b-=lr*b.grad
    return (w.item(), b.item())


def explain_lr():
    """TODO 7: return a short string (one or two sentences) describing what you saw
    in the learning-rate check below: what happened with lr=0.2 and why."""
    return "model overshoots the minimum and diverges with lr=0.2, while lr=0.01 converges to the minimum loss." 

    


def run_checks():
    # Part 1
    assert abs(loss(0.0, XS, YS) - 67.5) < 1e-9, "loss at w=0 should be 67.5"
    assert abs(loss(3.0, XS, YS)) < 1e-9, "loss at w=3 should be 0"
    print("ok  loss")

    assert abs(gradient(0.0, XS, YS) - (-45.0)) < 1e-9, "gradient at w=0 should be -45"
    print("ok  gradient")

    w = train_manual(XS, YS, lr=0.01, steps=100)
    assert abs(w - 3.0) < 1e-3, f"w should be close to 3, got {w}"
    print(f"ok  train_manual  w = {w:.6f}")

    small, good, huge = final_loss(0.001), final_loss(0.01), final_loss(0.2)
    print(f"    loss after 50 steps:  lr=0.001 -> {small:.4g}   lr=0.01 -> {good:.4g}   lr=0.2 -> {huge:.4g}")
    assert good < small, "lr=0.01 should learn faster than lr=0.001"
    assert huge > 67.5, "lr=0.2 should make the loss EXPLODE (above the starting loss 67.5)"
    print("ok  learning rate experiment")

    # Part 2
    g = autograd_gradient(0.0, XS, YS)
    assert abs(g - gradient(0.0, XS, YS)) < 1e-4, f"autograd {g} vs manual {gradient(0.0, XS, YS)}"
    print(f"ok  autograd gradient = {g:.4f} (matches your manual gradient)")

    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    ys = [2 * x + 1 for x in xs]  # y = 2x + 1
    w, b = fit_line(xs, ys, lr=0.05, steps=1000)
    assert abs(w - 2.0) < 1e-2 and abs(b - 1.0) < 1e-2, f"expected w~2, b~1, got w={w:.3f}, b={b:.3f}"
    print(f"ok  fit_line  w = {w:.3f}, b = {b:.3f}  (true values 2 and 1)")

    msg = explain_lr()
    assert isinstance(msg, str) and len(msg) > 20
    print("ok  your explanation:", msg)

    print("\nAll checks passed. Now answer the questions in lesson03_gradient_descent.md")


if __name__ == "__main__":
    run_checks()