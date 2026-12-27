# The Julia code of the Session 1 slides, in the same order. It is written by a script: the slides
# are the original.
#
# Best in VS Code: go through it with Shift+Enter, and look at each result.
# Or run all of it, in the course folder: julia julia/session1_digits.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "session1"))
Pkg.instantiate()  # installs the packages, the first time only

# ----- Demo Setup -----

function demo(x = rand(4))       # x: the four pixels
    W = [0.5  0.5  0.5 -0.5;     # weights
         0.5  0.5 -0.5  0.5]
    b = [0, 0]                   # biases

    y = W * x + b                # the network

    println("Simple Neural Network Demo")
    println("="^40)
    show_input(x)
    show_output(y)
    return y
end

# ----- Demo Setup: Drawing -----

function show_input(x)
    a, b, c, d = round.(x, digits=1)
    println("Input:")
    println("┌─────┬─────┐")
    println("│ $a │ $b │")
    println("├─────┼─────┤")
    println("│ $c │ $d │")
    println("└─────┴─────┘")
end

# (1,0) means `/`, so let's say any (q,r) means `/` as long as q > r
function show_output(y)
    box(s) = println("┌───┐\n│ $s │\n└───┘")
    println("Output:")
    y[1] >= y[2] && box("⟋")
    y[1] ≈ y[2] && println("or")
    y[2] >= y[1] && box("⟍")
end

# ----- Run Demo -----

demo([0,1,1,0])  # should give `/`

demo([1,0,0,1])  # should give `\`

# ----- Run Demo on unseen data -----

demo([0.5,0.1,0.2,0.4])  # square with shades of grey

# ----- 5×5 Pixel Digits -----

using LinearAlgebra

# Pixel data: 30 × 25 matrix. Each row = one digit, pixels read row-by-row from the 5×5 grid.
const PIXELS = Float64[
    # ——— variant a ———
    1 1 1 1 1 1 0 0 0 1 1 0 0 0 1 1 0 0 0 1 1 1 1 1 1;
    0 0 1 0 0 0 1 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0;
    1 1 1 1 0 0 0 0 0 1 0 1 1 1 0 1 0 0 0 0 1 1 1 1 1;
    1 1 1 1 1 0 0 0 0 1 0 1 1 1 0 0 0 0 0 1 1 1 1 1 1;
    0 0 1 1 0 0 1 0 1 0 1 0 0 1 0 1 1 1 1 1 0 0 0 1 0;
    1 1 1 1 1 1 0 0 0 0 1 1 1 1 0 0 0 0 0 1 1 1 1 1 0;
    1 1 1 1 1 1 0 0 0 0 1 1 1 1 1 1 0 0 0 1 1 1 1 1 1;
    1 1 1 1 1 0 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 0 1 0 0;
    1 1 1 1 1 1 0 0 0 1 1 1 1 1 1 1 0 0 0 1 1 1 1 1 1;
    1 1 1 1 1 1 0 0 0 1 1 1 1 1 1 0 0 0 0 1 1 1 1 1 1;
    # ——— variant b ———
    1 1 1 1 0 1 0 0 1 0 1 0 0 1 0 1 0 0 1 0 1 1 1 1 0;
    0 1 0 0 0 1 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0;
    1 1 1 0 0 0 0 0 1 0 0 1 1 0 0 1 0 0 0 0 1 1 1 1 0;
    1 1 1 1 0 0 0 0 1 0 0 1 1 0 0 0 0 0 1 0 1 1 1 1 0;
    0 1 1 0 0 1 0 1 0 0 1 0 1 0 0 1 1 1 1 0 0 0 1 0 0;
    1 1 1 1 0 1 0 0 0 0 1 1 1 0 0 0 0 0 1 0 1 1 1 0 0;
    1 1 1 1 0 1 0 0 0 0 1 1 1 1 0 1 0 0 1 0 1 1 1 1 0;
    1 1 1 1 0 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 0 1 0 0 0;
    1 1 1 1 0 1 0 0 1 0 1 1 1 1 0 1 0 0 1 0 1 1 1 1 0;
    1 1 1 1 0 1 0 0 1 0 1 1 1 1 0 0 0 0 1 0 1 1 1 1 0;
    # ——— variant c ———
    0 1 1 1 1 0 1 0 0 1 0 1 0 0 1 0 1 0 0 1 0 1 1 1 1;
    0 0 0 1 0 0 0 1 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0;
    0 1 1 1 0 0 0 0 0 1 0 0 1 1 0 0 1 0 0 0 0 1 1 1 1;
    0 1 1 1 1 0 0 0 0 1 0 0 1 1 0 0 0 0 0 1 0 1 1 1 1;
    0 0 1 1 0 0 1 0 1 0 0 1 0 1 0 0 1 1 1 1 0 0 0 1 0;
    0 1 1 1 1 0 1 0 0 0 0 1 1 1 0 0 0 0 0 1 0 1 1 1 0;
    0 1 1 1 1 0 1 0 0 0 0 1 1 1 1 0 1 0 0 1 0 1 1 1 1;
    0 1 1 1 1 0 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 0 1 0 0;
    0 1 1 1 1 0 1 0 0 1 0 1 1 1 1 0 1 0 0 1 0 1 1 1 1;
    0 1 1 1 1 0 1 0 0 1 0 1 1 1 1 0 0 0 0 1 0 1 1 1 1;
]
const LABELS = [0,1,2,3,4,5,6,7,8,9, 0,1,2,3,4,5,6,7,8,9, 0,1,2,3,4,5,6,7,8,9]

# ----- Input Encoding -----

PIXELS[2,:]'  # transpose so that you can see it

# ----- Julia: Training Data Setup -----

function one_hot(digit::Int)
    y = zeros(Float64, 10)
    y[digit + 1] = 1.0   # digit 0 → index 1, ..., digit 9 → index 10
    return y
end

X_train = [PIXELS[i, :] for i in 1:30];        # 30 vectors of length 25
Y_train = [one_hot(LABELS[i]) for i in 1:30];  # 30 vectors of length 10
@show Y_train[2,:] # show row 2 of output
@show X_train[2,:]; # show row 2 of input

# ----- Julia: Predict and Loss -----

predict(W, b, x) = W * x + b             # forward pass: 10-dim output

sample_loss(ŷ, y) = sum((ŷ .- y).^2)    # sum of squared errors for one sample

# Example: zero-weight model on digit-0 input
W0 = zeros(10, 25);  b0 = zeros(10)
y0 = Y_train[1]                          # the first image is a 0
ŷ0 = predict(W0, b0, X_train[1])         # ŷ0 = [0,…,0]
println("loss (zero weights): ", sample_loss(ŷ0, y0))  # (0-1)² + 0
println("loss (perfect pred): ", sample_loss(y0, y0))

# ----- Julia: Gradients -----

function sample_gradients(W, b, x, y)
    ŷ = predict(W, b, x)
    δ = 2.0 .* (ŷ .- y)    # ∂L/∂ŷ  (10-vector)
    ∇W = δ * x'             # ∂L/∂W  (10×25 outer product)
    ∇b = δ                  # ∂L/∂b  (10-vector)
    return ∇W, ∇b
end

# Example: same zero-weight model on digit-0 input
# ŷ=[0,…,0], y=[1,0,…,0]  →  δ = 2*(ŷ-y) = [-2,0,…,0]
∇W0, ∇b0 = sample_gradients(W0, b0, X_train[1], Y_train[1])
println("∇W size : ", size(∇W0))    # (10, 25)
println("∇W[1,:]   : ", ∇W0[1,:])   # first output reacts how to this W0?
println("∇W[2,:]   : ", ∇W0[2,:])   # second?
println("∇b[1]   : ", ∇b0[1])       # -2 → W, b for digit 0 must increase
println("∇b[2]   : ", ∇b0[2])       #  0 → digit-1 neuron unaffected

# ----- Julia: Average Gradient -----

function average_gradient(W, b, X, Y)
    ∇W = zeros(10, 25);  ∇b = zeros(10);  L = 0.0  # start at zero
    for (x, y) in zip(X, Y)
        gW, gb = sample_gradients(W, b, x, y)
        ∇W .+= gW;  ∇b .+= gb                      # accumulate sum
        L += sample_loss(predict(W, b, x), y)
    end
    n = length(X)
    return ∇W ./ n, ∇b ./ n, L / n                 # divide by n
end

# ----- Julia: Gradient Descent -----

function gradient_descent(X, Y; η=0.1, tol=5e-3, maxiter=10_000)
    W, b = 0.1 .* randn(10, 25), zeros(10)  # random weights, zero bias
    losses = Float64[]
    for i in 1:maxiter
        ∇W, ∇b, L = average_gradient(W, b, X, Y)
        push!(losses, L)
        gnorm = norm([vec(∇W); ∇b])
        if i % 2000 == 0
            println("step $i: loss=", round(L, digits=4))
        end
        if gnorm < tol
            println("Converged at step $i, loss=", round(L, digits=5))
            break
        end
        W .-= η .* ∇W;  b .-= η .* ∇b       # against the gradient
    end
    return W, b, losses
end

# ----- Training -----

using Random
Random.seed!(42)
W_opt, b_opt, loss_history = gradient_descent(X_train, Y_train);

# ----- Training Accuracy -----

function classify(W, b, x)
    scores = predict(W, b, x)
    return argmax(scores) - 1   # convert 1-indexed back to digit label
end

correct = sum(classify.(Ref(W_opt), Ref(b_opt), X_train) .== LABELS)
share = round(100correct / length(X_train), digits=1)
println("Training accuracy: $correct / $(length(X_train)) = $share%")

# ----- Prediction Scores -----

# Score matrix: one row per training sample, one column per digit class
all_scores = reduce(vcat, [predict(W_opt, b_opt, x)' for x in X_train])  # 30×10

# Sort samples by true label so each digit group is contiguous
perm = sortperm(LABELS)
sorted_scores = all_scores[perm, :]  # 30×10: one row per sample, one column per digit

# ----- Predicted Scores -----

sorted_scores[1:5,1:5]

# ----- Photo Negatives -----

X_neg = [1 .- x for x in X_train]
correct_neg = sum(classify.(Ref(W_opt), Ref(b_opt), X_neg) .== LABELS)
println("Negatives: $correct_neg / 30")

# ----- Just Train on Them, Too? -----

X_all = [X_train; X_neg];  Y_all = [Y_train; Y_train]
labels_all = [LABELS; LABELS]
Random.seed!(42)
W_all, b_all, loss_all = gradient_descent(X_all, Y_all; η=0.05)
correct_all = sum(classify.(Ref(W_all), Ref(b_all), X_all) .== labels_all)
println("Correct: $correct_all / 60, loss ", round(loss_all[end], digits=3))

# ----- A Hidden Layer -----

relu(z) = max(z, zero(z))
network(θ, x) = θ.W2 * relu.(θ.W1 * x .+ θ.b1) .+ θ.b2

# ----- A Number That Knows Its Slope -----

struct Dual <: Number
    value::Float64
    slope::Float64
end
Base.:+(a::Dual, b::Dual) = Dual(a.value + b.value, a.slope + b.slope)
Base.:-(a::Dual, b::Dual) = Dual(a.value - b.value, a.slope - b.slope)
Base.:*(a::Dual, b::Dual) = Dual(a.value * b.value,
                                 a.slope * b.value + a.value * b.slope)
Base.convert(::Type{Dual}, x::Real) = Dual(x, 0.0)    # constants: slope 0
Base.promote_rule(::Type{Dual}, ::Type{<:Real}) = Dual

# ----- Try It -----

f(w) = w^2 + 3w
f(Dual(2.0, 1.0))     # slope 1: we differentiate with respect to w

function power(w, n)
    y = w
    for _ in 2:n
        y = y * w
    end
    return y
end
power(Dual(2.0, 1.0), 3)     # 2³ = 8, and 3 ⋅ 2² = 12

# ----- Now Our Digits -----

Random.seed!(1)
W = randn(10, 25);  b = randn(10);  x = X_train[1];  y = Y_train[1]

W_dual = Dual.(W, 0.0)
W_dual[1, 3] = Dual(W[1, 3], 1.0)     # this one moves
sample_loss(predict(W_dual, b, x), y).slope

∇W, ∇b = sample_gradients(W, b, x, y)
∇W[1, 3]

# ----- In Practice: ForwardDiff.jl -----

using ForwardDiff
∇W_ad = ForwardDiff.gradient(W -> sample_loss(predict(W, b, x), y), W)
∇W_ad ≈ ∇W

# ----- What Does One Gradient Cost? -----

using Zygote
A = reduce(hcat, X_all);  B = reduce(hcat, Y_all)     # one column per image
batch_loss(θ, A, B) = sum(abs2, network(θ, A) .- B) / size(A, 2)
function initial_weights(H)
    (W1 = randn(H, 25) .* sqrt(2 / 25), b1 = zeros(H),
     W2 = randn(10, H) .* sqrt(1 / H), b2 = zeros(10))
end

# ----- Train the Hidden Layer -----

function train(θ, A, B; η=0.05, iterations=5_000)
    losses = Float64[]
    for _ in 1:iterations
        push!(losses, batch_loss(θ, A, B))
        ∇θ = Zygote.gradient(θ -> batch_loss(θ, A, B), θ)[1]    # new
        θ = map((p, ∇p) -> p .- η .* ∇p, θ, ∇θ)
    end
    return θ, losses
end

Random.seed!(42)
# A and B hold all images and all targets, one column each
θ_opt, loss_hidden = train(initial_weights(32), A, B)
guesses = [argmax(network(θ_opt, x)) - 1 for x in X_all]
correct_hidden = sum(guesses .== labels_all)
println("Correct: $correct_hidden / 60")
