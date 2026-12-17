#include "mnist-common.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static bool test_load(const std::string & path, const std::vector<uint8_t> & data,
                      const std::vector<size_t> & sizes, ggml_opt_dataset_t dataset,
                      bool (*load)(const std::string &, ggml_opt_dataset_t)) {
    bool success = true;
    for (size_t size : sizes) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write((const char *) data.data(), size);
        file.close();
        if (!file) {
            fprintf(stderr, "failed to write test file %s\n", path.c_str());
            return false;
        }

        const bool expected = size == data.size();
        const bool loaded = load(path, dataset);
        if (loaded != expected) {
            fprintf(stderr, "%s: size %zu: expected load result %d, got %d\n",
                    path.c_str(), size, expected, loaded);
            success = false;
        }
    }
    std::remove(path.c_str());
    return success;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s test-directory\n", argv[0]);
        return 1;
    }

    const std::string directory = argv[1];
    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
            GGML_TYPE_F32, GGML_TYPE_F32, MNIST_NINPUT, MNIST_NCLASSES, 2, 1);

    std::vector<uint8_t> images = {0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 28, 0, 0, 0, 28};
    images.resize(16 + MNIST_NINPUT, 0);
    images.resize(16 + 2*MNIST_NINPUT, 255);
    const std::vector<uint8_t> labels = {0, 0, 8, 1, 0, 0, 0, 2, 3, 7};

    bool success = test_load(directory + "/mnist-test-images.bin", images,
                            {16 + MNIST_NINPUT, images.size() - 1, images.size()}, dataset, mnist_image_load);
    success = test_load(directory + "/mnist-test-labels.bin", labels,
                        {labels.size() - 1, labels.size()}, dataset, mnist_label_load) && success;

    const float * data_images = ggml_get_data_f32(ggml_opt_dataset_data(dataset));
    const float * data_labels = ggml_get_data_f32(ggml_opt_dataset_labels(dataset));
    for (int i = 0; i < 2*MNIST_NINPUT; ++i) {
        const float expected = i < MNIST_NINPUT ? 0.0f : 1.0f;
        if (data_images[i] != expected) {
            fprintf(stderr, "incorrect image normalization at %d\n", i);
            success = false;
        }
    }
    for (int i = 0; i < 2*MNIST_NCLASSES; ++i) {
        const float expected = i == 3 || i == MNIST_NCLASSES + 7 ? 1.0f : 0.0f;
        if (data_labels[i] != expected) {
            fprintf(stderr, "incorrect label encoding at %d\n", i);
            success = false;
        }
    }

    ggml_opt_dataset_free(dataset);
    return success ? 0 : 1;
}
