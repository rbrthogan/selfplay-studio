"""Metal source shared by the search extension and standalone stack benchmark."""

# Keep the shader in the Python package so source installs and wheels load the
# same program without a build-time Metal compiler or external shader files.
STACK = r"""
// Fixed Large actor. One SIMD group covers one spatial cell,
// all 32 games and TILE output channels. All activations stay in NHWC order.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if HALF_IO
using Storage = half;
using Tile = simdgroup_half8x8;

// Keep the interface to the stem and the final projections FP32.
kernel void compress(device const float4 *src [[buffer(0)]],
                     device half4 *dst [[buffer(1)]], uint index [[thread_position_in_grid]]) {
    dst[index] = half4(src[index]);
}

kernel void expand(device const half4 *src [[buffer(0)]],
                   device float4 *dst [[buffer(1)]], uint index [[thread_position_in_grid]]) {
    dst[index] = float4(src[index]);
}
#else
using Storage = float;
using Tile = simdgroup_float8x8;
#endif

#if HALF_ACC
using Acc = half;
using Sum = simdgroup_half8x8;
#else
using Acc = float;
using Sum = simdgroup_float8x8;
#endif

kernel void conv(device const Storage *x [[buffer(0)]],
                 device const Storage *w [[buffer(1)]],
                 device const float *bias [[buffer(2)]],
                 device Storage *y [[buffer(3)]],
                 device const Storage *skip [[buffer(4)]],
                 uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int C = 192, N = 32, M = TILE / 8, stride = C * HEIGHT * WIDTH;
    const int cell = group.y, col = cell % WIDTH, row = cell / WIDTH;
    const int f = group.x * TILE;
    Sum acc[4][M];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < M; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<Acc, 8>(Acc(0));

    for (int r = max(0, 1 - row); r < min(3, HEIGHT + 1 - row); ++r) {
        for (int s = max(0, 1 - col); s < min(3, WIDTH + 1 - col); ++s) {
            const int pos = cell + (r - 1) * WIDTH + s - 1;
            // Optionally keep the weights for a 16-channel tile contiguous.
            constexpr int pitch = PACKED ? TILE : C;
            const int k = (3 * r + s) * C * pitch + (PACKED ? f * 9 * C : f);
#if HALF_IO && !HALF_ACC
#if HEIGHT == 6
            #pragma clang loop unroll_count(2)
#else
            #pragma clang loop unroll_count(6)
#endif
#else
            #pragma clang loop unroll_count(4)
#endif
            for (int c = 0; c < C; c += 8) {
                Tile a[4], b[M];
                #pragma clang loop unroll(full)
                for (int j = 0; j < M; ++j)
                    simdgroup_load(b[j], w + k + c * pitch + j * 8, pitch);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(a[i], x + (8 * i * HEIGHT * WIDTH + pos) * C + c, stride);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < M; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < M; ++j) {
        simdgroup_float8x8 b;
        simdgroup_load(b, bias + f + j * 8, 0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const int out = (i * 8 * HEIGHT * WIDTH + cell) * C + f + j * 8;
            Tile residual, output;
            if (skip) simdgroup_load(residual, skip + out, stride);
            for (int e = 0; e < 2; ++e) {
                float v = float(acc[i][j].thread_elements()[e]) + b.thread_elements()[e];
                if (skip) v += float(residual.thread_elements()[e]);
                output.thread_elements()[e] = Storage(max(v, 0.0f));
            }
            simdgroup_store(output, y + out, stride);
        }
    }
}
"""

# Direct and Winograd stacks share the same FP32 stem and projection weights.
_ENDPOINTS = r"""
kernel void stem(device const float *x [[buffer(0)]],
                 device const float4 *w [[buffer(1)]],
                 device Activation4 *y [[buffer(2)]],
                 uint index [[thread_position_in_grid]]) {
    constexpr int groups = CHANNELS / 4, cells = HEIGHT * WIDTH;
    const int f = index % groups, pos = index / groups;
    const int col = pos % WIDTH, row = (pos % cells) / WIDTH;
    float4 v = w[9 * PLANES * groups + f];
    for (int r = max(0, 1 - row); r < min(3, HEIGHT + 1 - row); ++r) {
        for (int s = max(0, 1 - col); s < min(3, WIDTH + 1 - col); ++s) {
            const int a = (pos + (r - 1) * WIDTH + s - 1) * PLANES;
            const int b = (3 * r + s) * PLANES;
            for (int c = 0; c < PLANES; ++c)
                v += x[a + c] * w[(b + c) * groups + f];
        }
    }
    y[index] = Activation4(max(v, 0.0f));
}

// One threadgroup per board. Stride over the planes and policy outputs:
// both can exceed the number of lanes (e.g. 4,672 chess actions).
kernel void heads(device const Activation *x [[buffer(0)]],
                  device const float *w [[buffer(1)]],
                  device float *y [[buffer(2)]],
                  uint game [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    constexpr int cells = HEIGHT * WIDTH, hidden = HIDDEN, C = CHANNELS;
    threadgroup float features[3 * cells], units[hidden];
    device const float *policy = w + (C + 1) * 3;
    device const float *dense = policy + (2 * cells + 1) * ACTIONS;
    device const float *value = dense + (cells + 1) * hidden;
    device float *out = y + game * (ACTIONS + 1);
    for (int id = lane; id < 3 * cells; id += hidden) {
        const int plane = id < 2 * cells ? id % 2 : 2;
        const int cell = id < 2 * cells ? id / 2 : id - 2 * cells;
        device const Activation *in = x + (game * cells + cell) * C;
        float sum = w[C * 3 + plane];
        #pragma clang loop unroll_count(8)
        for (int i = 0; i < C; ++i) sum += float(in[i]) * w[i * 3 + plane];
        features[id] = max(sum, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int action = lane; action < ACTIONS; action += hidden) {
        float sum = policy[2 * cells * ACTIONS + action];
        for (int i = 0; i < 2 * cells; ++i)
            sum += features[i] * policy[i * ACTIONS + action];
        out[action] = sum;
    }
    float sum = dense[cells * hidden + lane];
    for (int i = 0; i < cells; ++i)
        sum += features[2 * cells + i] * dense[i * hidden + lane];
    units[lane] = max(sum, 0.0f) * value[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 32) {
        float partial = 0;
        for (int i = lane; i < hidden; i += 32) partial += units[i];
        float total = simd_sum(partial);
        if (!lane) out[ACTIONS] = tanh(total + value[hidden]);
    }
}
"""

POLICY = (
    STACK
    + r"""
#define CHANNELS 192
#define HIDDEN 384
using Activation = half;
using Activation4 = half4;
"""
    + _ENDPOINTS
)

# FP32 Winograd for 3x3 filters. Full tiles produce either 3x3 outputs
# with 25 products per channel pair, or 4x4 outputs with 36 products.
WINOGRAD = (
    r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using Activation = float;
using Activation4 = float4;
using Tile = simdgroup_float8x8;

// Use a 3x3 output tile when it needs the same grid as 4x4 and
// both axes span multiple tiles. Keep 4x4 on smaller networks and on
// Medium grids larger than 6x6, where full searches gave mixed results.
// The host still allocates a 36-plane stride and dispatches the same grid.
#define SAME_GRID(n) (((n)+2)/3 == ((n)+3)/4)
#define SHORT_TILES (CHANNELS >= 192 || (CHANNELS == 128 && HEIGHT <= 6 && WIDTH <= 6))
#if SHORT_TILES && HEIGHT >= 5 && WIDTH >= 5 && SAME_GRID(HEIGHT) && SAME_GRID(WIDTH)
constant constexpr int side = 3;
// Points 0, ±3/4, 2 and infinity.
constant constexpr float A = 0.75f, B = 2.f;
constant constexpr float AA = A*A, BB = B*B;

inline void filterTile(thread float *y, thread const float *x) {
    y[0] = x[0] * (1.f/(AA*B));
    y[1] = (x[0] + A*x[1] + AA*x[2]) * (1.f/(2*AA*(A-B)));
    y[2] = (x[0] - A*x[1] + AA*x[2]) * (-1.f/(2*AA*(A+B)));
    y[3] = (x[0] + B*x[1] + BB*x[2]) * (1.f/(B*(BB-AA)));
    y[4] = x[2];
}

inline void inputTile(thread float *y, thread const float *x) {
    float p = x[3] - B*x[2], q = A*x[2] - A*B*x[1];
    float r = x[2] - B*x[1];
    y[0] = p - AA*(x[1] - B*x[0]);
    y[1] = p + q;
    y[2] = p - q;
    y[3] = x[3] - AA*x[1];
    y[4] = x[4] - B*x[3] - AA*r;
}

inline void outputTile(thread float *y, thread const float *x) {
    float a = x[1]+x[2], b = x[1]-x[2];
    y[0] = x[0]+a+x[3];
    y[1] = A*b+B*x[3];
    y[2] = AA*a+BB*x[3]+x[4];
}
#else
constant constexpr int side = 4;
// Interpolation points 0, ±5/8, ±3/2 and infinity. These binary fractions
// keep the transforms better conditioned on the measured networks
// than ±1 and ±2. The same points must be used in all three transforms.
constant constexpr float A = 0.625f, B = 1.5f;
constant constexpr float AA = A*A, BB = B*B;

inline void filterTile(thread float *y, thread const float *x) {
    constexpr float u = 1.f / (2*AA*(AA-BB)), v = 1.f / (2*BB*(BB-AA));
    y[0] = x[0] * (1.f / (AA*BB));
    y[1] = (x[0] + A*x[1] + AA*x[2]) * u;
    y[2] = (x[0] - A*x[1] + AA*x[2]) * u;
    y[3] = (x[0] + B*x[1] + BB*x[2]) * v;
    y[4] = (x[0] - B*x[1] + BB*x[2]) * v;
    y[5] = x[2];
}

inline void inputTile(thread float *y, thread const float *x) {
    float p = x[4] - BB*x[2], q = A*x[3] - A*BB*x[1];
    float u = x[4] - AA*x[2], v = B*x[3] - B*AA*x[1];
    y[0] = AA*BB*x[0] - (AA+BB)*x[2] + x[4];
    y[1] = p+q;
    y[2] = p-q;
    y[3] = u+v;
    y[4] = u-v;
    y[5] = AA*BB*x[1] - (AA+BB)*x[3] + x[5];
}

inline void outputTile(thread float *y, thread const float *x) {
    float a = x[1]+x[2], b = x[1]-x[2], c = x[3]+x[4], d = x[3]-x[4];
    y[0] = x[0]+a+c;
    y[1] = A*b+B*d;
    y[2] = AA*a+BB*c;
    y[3] = A*AA*b+B*BB*d+x[5];
}
#endif
constant constexpr int extent = side + 2;
constant constexpr int planesPerTile = extent * extent;

// Transform each 3x3 input/output channel pair once per frozen snapshot.
kernel void filters(device const float *weights [[buffer(0)]],
                    device float *out [[buffer(1)]], uint index [[thread_position_in_grid]]) {
    constexpr int stride = CHANNELS * CHANNELS;
    int layer = index / stride, pair = index % stride;
    device const float *w = weights + layer * (9*stride + CHANNELS) + pair;
    float tmp[extent][3];
    for (int i = 0; i < 3; ++i) {
        float a[3], b[extent];
        for (int j = 0; j < 3; ++j) a[j] = w[(i*3+j)*stride];
        filterTile(b, a);
        for (int j = 0; j < extent; ++j) tmp[j][i] = b[j];
    }
    for (int j = 0; j < extent; ++j) {
        float b[extent];
        filterTile(b, tmp[j]);
        for (int i = 0; i < extent; ++i) out[(layer*36+i*extent+j)*stride+pair] = b[i];
    }
}

// Each plane is a 16 by C matrix, one row per tile. Tiles belonging to
// different boards may share a matrix, but never mix their input cells.
constant constexpr int tileCols = (WIDTH + side - 1) / side;
constant constexpr int tileCount = tileCols * ((HEIGHT + side - 1) / side);
constant constexpr int planeSize = 16 * CHANNELS;
inline int offset(uint index) {
    return (index / planeSize) * 36 * planeSize + index % planeSize;
}

kernel void transform(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      constant uint &validTiles [[buffer(2)]],
                      uint index [[thread_position_in_grid]]) {
    uint t = index / CHANNELS;
    if (t >= validTiles) {
        for (int i = 0; i < planesPerTile; ++i) y[i*planeSize+offset(index)] = 0.f;
        return;
    }
    int board = t/tileCount, tile = t%tileCount;
    int row = tile/tileCols*side-1, col = tile%tileCols*side-1;
    device const float *src = x + board*HEIGHT*WIDTH*CHANNELS + index%CHANNELS;
    float tmp[extent][extent];
    #pragma clang loop unroll(full)
    for (int i = 0; i < extent; ++i) {
        float a[extent], b[extent];
        for (int j = 0; j < extent; ++j) {
            a[j] = (uint(row+i) < HEIGHT && uint(col+j) < WIDTH)
                ? src[((row+i)*WIDTH+col+j)*CHANNELS] : 0;
        }
        inputTile(b, a);
        for (int j = 0; j < extent; ++j) tmp[j][i] = b[j];
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < extent; ++j) {
        float b[extent];
        inputTile(b, tmp[j]);
        for (int i = 0; i < extent; ++i) y[(i*extent+j)*planeSize+offset(index)] = b[i];
    }
}

// One SIMD group accumulates 16 rows and 32 output channels for one plane.
kernel void multiply(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *y [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]]) {
    constexpr int C = CHANNELS;
    if (group.z >= planesPerTile) return;
    int p = group.z, f = group.x*32, base = (group.y*36+p)*planeSize;
    Tile acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8>(0.f);
    #pragma clang loop unroll_count(2)
    for (int k = 0; k < C; k += 8) {
        Tile b[4];
        for (int j = 0; j < 4; ++j) simdgroup_load(b[j], w+(p*C+k)*C+f+8*j, C);
        for (int i = 0; i < 2; ++i) {
            Tile a;
            simdgroup_load(a, x+base+i*8*C+k, C);
            for (int j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], y+base+i*8*C+f+8*j, C);
}

kernel void inverse(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    device const float *bias [[buffer(2)]], device const float *skip [[buffer(3)]],
                    uint index [[thread_position_in_grid]]) {
    int t = index / CHANNELS, board = t/tileCount, tile = t%tileCount, c = index%CHANNELS;
    int row = tile/tileCols*side, col = tile%tileCols*side;
    float tmp[side][extent];
    #pragma clang loop unroll(full)
    for (int i = 0; i < extent; ++i) {
        float a[extent], b[side];
        for (int j = 0; j < extent; ++j) a[j] = x[(i*extent+j)*planeSize+offset(index)];
        outputTile(b, a);
        for (int j = 0; j < side; ++j) tmp[j][i] = b[j];
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < side; ++j) {
        float b[side];
        outputTile(b, tmp[j]);
        for (int i = 0; i < side; ++i) {
            if (row+i >= HEIGHT || col+j >= WIDTH) continue;
            int out = ((board*HEIGHT+row+i)*WIDTH+col+j)*CHANNELS+c;
            float v = b[i]+bias[c];
            if (skip) v += skip[out];
            y[out] = max(0.f,v);
        }
    }
}
"""
    + _ENDPOINTS
)
