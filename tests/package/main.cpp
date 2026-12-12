// Links and runs one forward pass through the installed library: enough to
// catch missing headers, unexported link dependencies, and absolute paths
// baked into the package config.
#include "grad/transformer/gpt_model.h"
#include "grad/transformer/tensor.h"
#include "grad/transformer/variable.h"

#include <iostream>

int main() {
    constexpr int vocab_size = 64;
    grad::GPTModel model(vocab_size, 16, 1, 2, 8, 0.0f);

    grad::Tensor input(4, 1);
    for (int i = 0; i < 4; i++) {
        input.setValue(i, 0, static_cast<float>(i + 1));
    }
    auto logits = model.forward(grad::Variable::create(input, false), false);
    const bool ok = logits->getData().getCols() == static_cast<size_t>(model.getVocabSize());
    logits->release_graph();
    std::cout << (ok ? "grad::core package OK" : "unexpected logits shape") << std::endl;
    return ok ? 0 : 1;
}
