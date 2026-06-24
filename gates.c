#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

typedef float trainSet_t[][3];

trainSet_t trainAnd = {
    {1, 0, 0},
    {0, 0, 0},
    {0, 1, 0},
    {1, 1, 1},
    {1, 1, 1},
    {1, 1, 1},
};

trainSet_t trainOr = {
    {1, 0, 1},
    {0, 0, 0},
    {0, 1, 1},
    {1, 1, 1},
    {0, 0, 0},
    {0, 0, 0},
};

trainSet_t trainNAnd = {
    {1, 0, 1},
    {0, 0, 1},
    {0, 1, 1},
    {1, 1, 0},
    {1, 1, 0},
    {1, 1, 0},
};

trainSet_t trainXOr = {
    {1, 0, 1},
    {0, 0, 0},
    {0, 1, 1},
    {1, 1, 0},
};

#define trainSize(train) (sizeof(train)/sizeof(train[0]))

float sigmoidf(float i) {
    return 1.f / (1.f + expf(i));
}

typedef struct {
     float w1, w2, b;
} neoron_t;
float forward(neoron_t n, float *input) {
    return sigmoidf((n.w1*input[0])+(n.w2*input[1])+n.b);
}

float cost(neoron_t n, float train[][3], size_t size) {
    float c = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float d = forward(n, train[i])-train[i][2];
        c += d*d;
    }
    c /= size;
    return c;
}

float randFloat() {
    return (float)rand()/(float)RAND_MAX;
}

int main(void) {
    time_t seed = time(0);
    // A good seed gives a good plant
    // 2023 had the best ones
    seed = 1782285721;
    srand(seed);
    printf("seed = %ld\n", seed);
    //srand(69);
    neoron_t n = {
        .w1 = randFloat()*10.0f,
        .w2 = randFloat()*10.0f,
        .b = randFloat(),
    };
    float esp = 1e-2;
    float rate = 1e-1;

    struct {size_t, trainSet_t} trains[3] = {
        trainAnd, trainOr, trainNAnd, trainXOr
    };

    trainSet_t input = trainOr;

    for (int i = 0; i < 2; ++i) {
        trainSet_t train = trains[i];
        size_t size = trainSize(train);
        printf("w1 = %f, w2 = %f, b = %f, cost = %f\n", n.w1, n.w2, n.b, cost(n, train, size));
        for (int i = 0; i < 1000 * 1000; ++i) {
            neoron_t w1e = {
                .w1 = n.w1 + esp,
                .w2 = n.w2,
                .b = n.b
            };
            neoron_t w2e = {
                .w1 = n.w1,
                .w2 = n.w2 + esp,
                .b = n.b
            };
            neoron_t be = {
                .w1 = n.w1,
                .w2 = n.w2,
                .b = n.b + esp
            };
            float dcost1 = (cost(w1e, train, size)-cost(n, train, size))/esp;
            float dcost2 = (cost(w2e, train, size)-cost(n, train, size))/esp;
            float dbias = (cost(be, train, size)-cost(n, train, size))/esp;
            n.w1 -= dcost1*rate;
            n.w2 -= dcost2*rate;
            n.b -= dbias*rate;
        }
        printf("w1 = %f, w2 = %f, b = %f, cost = %f\n", n.w1, n.w2, n.b, cost(n, trainAnd, size));
        printf("1 | 0 = %f\n", forward(n, trainAnd[0]));
    }

    return 0;
}
