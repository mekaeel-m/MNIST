#include <gtest/gtest.h>
#include <cmath>
#include <functional>
#include <vector>

#include "mnist/layers.hpp"
#include "mnist/tensor.hpp"

using mnist::Linear;
using mnist::ReLU;
using mnist::SoftmaxCrossEntropy;
using mnist::Tensor;

// ---- Finite-difference gradient checker -----------------------------------

// Robust relative error: |numeric - analytic| / (max(|n|, |a|) + abs_tol).
// abs_tol prevents saturation to 1.0 when the true gradient at this index is
// zero — there |numeric| is just FP noise on the loss, and we'd otherwise
// flag the test as failing while reporting an unhelpful rel_err of exactly 1.
static float rel_err(float numeric, float analytic, float abs_tol = 1e-4f) {
    float denom = std::max(std::abs(numeric), std::abs(analytic)) + abs_tol;
    return std::abs(numeric - analytic) / denom;
}

// f: Tensor → scalar
// x: input point (will be perturbed in place, then restored)
// dx_analytic: analytic gradient w.r.t. x (same shape as x)
// Returns max relative error.
static float gradcheck(std::function<float(Tensor&)> f, Tensor& x,
                       const Tensor& dx_analytic, float eps = 1e-3f) {
    float max_e = 0.0f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        float orig = x.data()[i];
        x.data()[i] = orig + eps;
        float fp = f(x);
        x.data()[i] = orig - eps;
        float fm = f(x);
        x.data()[i] = orig;

        float numeric  = (fp - fm) / (2.0f * eps);
        float analytic = dx_analytic.data()[i];
        max_e = std::max(max_e, rel_err(numeric, analytic));
    }
    return max_e;
}

static Tensor make_input(std::size_t R, std::size_t C, float base = 0.1f) {
    Tensor t(R, C);
    for (std::size_t i = 0; i < t.size(); ++i)
        t.data()[i] = base + static_cast<float>(i) * 0.05f - static_cast<float>(R * C) * 0.025f;
    return t;
}

// ---- ReLU gradcheck -------------------------------------------------------

TEST(GradCheck, ReLU) {
    ReLU relu;
    // Offset by 0.3 so no input lands at exactly 0 (ReLU is non-differentiable there).
    Tensor x = make_input(2, 4, 0.3f);

    // Analytic gradient.
    relu.forward(x);
    Tensor dY(2, 4); dY.fill(1.0f);
    Tensor dx_analytic = relu.backward(dY);

    // Finite differences: loss = sum(relu(x)).
    auto loss_fn = [&](Tensor& xp) -> float {
        Tensor y = relu.forward(xp);
        float s = 0;
        for (std::size_t i = 0; i < y.size(); ++i) s += y.data()[i];
        return s;
    };

    float err = gradcheck(loss_fn, x, dx_analytic);
    EXPECT_LT(err, 1e-2f) << "ReLU grad error = " << err;
}

// ---- Linear gradcheck w.r.t. input ---------------------------------------

TEST(GradCheck, LinearInput) {
    Linear lin(4, 3, 7);
    Tensor x = make_input(2, 4);

    // Analytic.
    Tensor y = lin.forward(x);
    Tensor dY(2, 3); dY.fill(1.0f);
    Tensor dx_analytic = lin.backward(dY);

    auto loss_fn = [&](Tensor& xp) -> float {
        Tensor yp = lin.forward(xp);
        float s = 0;
        for (std::size_t i = 0; i < yp.size(); ++i) s += yp.data()[i];
        return s;
    };

    float err = gradcheck(loss_fn, x, dx_analytic);
    EXPECT_LT(err, 1e-2f) << "Linear input grad error = " << err;
}

// ---- Linear gradcheck w.r.t. weights -------------------------------------
// This is the path that regressed silently when dW was being read with the
// wrong stride. Now wired up so the trip-wire actually catches it.

TEST(GradCheck, LinearWeights) {
    Linear lin(4, 3, 11);
    // Use base=0.3 so x's two rows don't cancel column-wise.  With the default
    // base the expected dW has a zero entry, and float-summation noise
    // dominates the relative-error denominator there for a linear-in-W loss.
    Tensor x = make_input(2, 4, 0.3f);

    // Analytic dW.
    Tensor y = lin.forward(x);
    Tensor dY(2, 3); dY.fill(1.0f);
    lin.backward(dY);

    // Snapshot dW so we can compare while we perturb W.
    std::vector<Tensor*> params, grads;
    lin.parameters(params, grads);
    Tensor& W = *params[0];           // [out, in] = [3, 4]
    Tensor  dW_analytic = grads[0]->clone();

    // Closure: loss(W) = sum(forward(x))  with the *current* W.
    auto loss_fn = [&]() -> float {
        Tensor yp = lin.forward(x);
        float s = 0;
        for (std::size_t i = 0; i < yp.size(); ++i) s += yp.data()[i];
        return s;
    };

    const float eps = 1e-3f;
    float max_e = 0.0f;
    for (std::size_t i = 0; i < W.size(); ++i) {
        float orig = W.data()[i];
        W.data()[i] = orig + eps;  float fp = loss_fn();
        W.data()[i] = orig - eps;  float fm = loss_fn();
        W.data()[i] = orig;

        float numeric  = (fp - fm) / (2.0f * eps);
        float analytic = dW_analytic.data()[i];
        max_e = std::max(max_e, rel_err(numeric, analytic));
    }
    EXPECT_LT(max_e, 1e-2f) << "Linear dW grad error = " << max_e;
}

// ---- Linear gradcheck w.r.t. bias ----------------------------------------

TEST(GradCheck, LinearBias) {
    Linear lin(4, 3, 13);
    Tensor x = make_input(2, 4, 0.3f);

    Tensor y = lin.forward(x);
    Tensor dY(2, 3); dY.fill(1.0f);
    lin.backward(dY);

    std::vector<Tensor*> params, grads;
    lin.parameters(params, grads);
    Tensor& b = *params[1];
    Tensor  db_analytic = grads[1]->clone();

    auto loss_fn = [&]() -> float {
        Tensor yp = lin.forward(x);
        float s = 0;
        for (std::size_t i = 0; i < yp.size(); ++i) s += yp.data()[i];
        return s;
    };

    const float eps = 1e-3f;
    float max_e = 0.0f;
    for (std::size_t i = 0; i < b.size(); ++i) {
        float orig = b.data()[i];
        b.data()[i] = orig + eps;  float fp = loss_fn();
        b.data()[i] = orig - eps;  float fm = loss_fn();
        b.data()[i] = orig;

        float numeric  = (fp - fm) / (2.0f * eps);
        float analytic = db_analytic.data()[i];
        max_e = std::max(max_e, rel_err(numeric, analytic));
    }
    EXPECT_LT(max_e, 1e-2f) << "Linear db grad error = " << max_e;
}

// ---- SoftmaxCrossEntropy gradcheck ----------------------------------------

TEST(GradCheck, SoftmaxCE) {
    SoftmaxCrossEntropy sce;
    std::vector<uint8_t> labels = {2, 0};
    sce.set_targets(labels);
    Tensor logits = make_input(2, 4, 0.0f);

    // Analytic.
    Tensor loss = sce.forward(logits);
    Tensor dscale(1, 1); dscale.data()[0] = 1.0f;
    Tensor dx_analytic = sce.backward(dscale);

    auto loss_fn = [&](Tensor& lp) -> float {
        Tensor l = sce.forward(lp);
        return l.data()[0];
    };

    float err = gradcheck(loss_fn, logits, dx_analytic);
    EXPECT_LT(err, 1e-2f) << "SoftmaxCE grad error = " << err;
}
