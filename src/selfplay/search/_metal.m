/* Fixed-shape inference for the frozen board policy on Apple silicon.
 * Python supplies contiguous NHWC boards and HWIO kernels, both as bytes.
 * Only a copied graph job may run on GCD. Python and the tree stay on the actor. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#define CAPSULE "selfplay.search._metal.FrozenPolicy"

// These names are static for the full lifetime of each capsule.
#define RETIRED CAPSULE ".retired"
#define SPENT CAPSULE ".spent"

typedef struct {
    int batch, height, width, planes, actions, channels, blocks, hidden;
} Dimensions;

static int valid_dimensions(Dimensions s) {
    return s.batch > 0 && s.batch <= 128 &&
           s.height > 0 && s.height <= 19 && s.width > 0 && s.width <= 19 &&
           s.planes > 0 && s.planes <= 128 && s.actions > 0 && s.actions <= 8192 &&
           s.channels > 0 && s.channels <= 384 && s.blocks >= 0 && s.blocks <= 24 &&
           s.hidden > 0 && s.hidden <= 768;
}

static BOOL preview_dimensions(Dimensions s) {
    return s.batch == 12 && s.channels == 24 && s.blocks == 1 && s.hidden == 64 &&
        ((s.height == 6 && s.width == 7 && s.planes == 5 && s.actions == 7) ||
         (s.height == 3 && s.width == 12 && s.planes == 6 && s.actions == 36));
}

/* Called only after checking every dimension. The largest legal model has
 * fewer than 71 million parameters. Use 64-bit sizes for all byte counts. */
static size_t parameter_bytes(Dimensions s) {
    size_t cells = (size_t)s.height * s.width, channels = s.channels;
    size_t stem = (9 * s.planes + 1) * channels;
    size_t residuals = 2 * s.blocks * (9 * channels + 1) * channels;
    size_t projection = (channels + 1) * 3;
    size_t policy = (2 * cells + 1) * s.actions;
    size_t value = (cells + 1) * s.hidden + s.hidden + 1;
    return (stem + residuals + projection + policy + value) * sizeof(float);
}

static BOOL large_dimensions(Dimensions s) {
    return s.batch == 32 && s.channels == 192 && s.blocks == 12 && s.hidden == 384 &&
        ((s.height == 6 && s.width == 7 && s.planes == 5 && s.actions == 7) ||
         (s.height == 3 && s.width == 12 && s.planes == 6 && s.actions == 36));
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> lib,
                                            NSString *name, NSUInteger threads) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:NULL];
    return pipe.threadExecutionWidth == 32 && pipe.maxTotalThreadsPerThreadgroup >= threads
        ? pipe : nil;
}

// The Large layout is checked before allocation. Only the residual stack uses
// half weights and activations. One serial encoder orders all data dependencies.
@interface SPHalfStack : NSObject {
    int cells, tile;
    id<MTLComputePipelineState> stem, conv, heads;
    id<MTLBuffer> first, last, kernels, biases, scratch[3];
}
- (instancetype)initOn:(id<MTLDevice>)device shape:(Dimensions)s
                weights:(const char *)data source:(NSString *)source;
- (BOOL)run:(id<MTLCommandQueue>)queue input:(id<MTLBuffer>)input output:(id<MTLBuffer>)output;
@end

@implementation SPHalfStack
- (instancetype)initOn:(id<MTLDevice>)device shape:(Dimensions)s
                weights:(const char *)data source:(NSString *)source {
    self = [super init];
    if (!self || !large_dimensions(s) || !source.length) return nil;
    cells = s.height * s.width;
    tile = s.height == 6 ? 16 : 24;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{
        @"HEIGHT": @(s.height), @"WIDTH": @(s.width), @"PLANES": @(s.planes),
        @"ACTIONS": @(s.actions), @"TILE": @(tile), @"PACKED": @0,
        @"HALF_IO": @1, @"HALF_ACC": @1
    };
    opt.fastMathEnabled = NO;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:opt error:&error];
    if (!lib) {
        PyErr_Format(PyExc_RuntimeError, "Metal FP16 shader: %s", error.localizedDescription.UTF8String);
        return nil;
    }
    stem = pipeline(device, lib, @"stem", 128);
    conv = pipeline(device, lib, @"conv", 32);
    heads = pipeline(device, lib, @"heads", 384);
    if (!stem || !conv || !heads) return nil;

    const size_t floats = 9 * 192 * 192, start = (9 * s.planes + 1) * 192;
    const size_t stop = start + 24 * (floats + 192);
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    first = [device newBufferWithBytes:data length:start * sizeof(float) options:shared];
    last = [device newBufferWithBytes:data + stop * sizeof(float)
        length:parameter_bytes(s) - stop * sizeof(float) options:shared];
    kernels = [device newBufferWithLength:24 * floats * sizeof(__fp16) options:shared];
    biases = [device newBufferWithLength:24 * 192 * sizeof(float) options:shared];
    if (!first || !last || !kernels.contents || !biases.contents) return nil;
    const float *src = (const float *)data + start;
    __fp16 *dst = kernels.contents;
    float *bias = biases.contents;
    for (int i = 0; i < 24; ++i) {
        for (size_t j = 0; j < floats; ++j) dst[j] = src[j];
        memcpy(bias, src + floats, 192 * sizeof(float));
        src += floats + 192;
        dst += floats;
        bias += 192;
    }
    for (int i = 0; i < 3; ++i) {
        scratch[i] = [device newBufferWithLength:32 * cells * 192 * sizeof(__fp16)
            options:MTLResourceStorageModePrivate];
        if (!scratch[i]) return nil;
    }
    return self;
}

- (BOOL)run:(id<MTLCommandQueue>)queue input:(id<MTLBuffer>)input output:(id<MTLBuffer>)output {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return NO;
    [enc setComputePipelineState:stem];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:first offset:0 atIndex:1];
    [enc setBuffer:scratch[0] offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(32 * cells * 192 / 4, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:conv];
    for (int i = 0; i < 24; ++i) {
        // At layer i the current tensor is i%3. Keep the previous one alive
        // across the second convolution for the fused skip addition.
        [enc setBuffer:scratch[i % 3] offset:0 atIndex:0];
        [enc setBuffer:kernels offset:i * 9 * 192 * 192 * sizeof(__fp16) atIndex:1];
        [enc setBuffer:biases offset:i * 192 * sizeof(float) atIndex:2];
        [enc setBuffer:scratch[(i + 1) % 3] offset:0 atIndex:3];
        [enc setBuffer:(i % 2 ? scratch[(i + 2) % 3] : nil) offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(192 / tile, cells, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc setComputePipelineState:heads];
    [enc setBuffer:scratch[0] offset:0 atIndex:0];
    [enc setBuffer:last offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted;
}
@end

static BOOL winograd_dimensions(Dimensions s) {
    return valid_dimensions(s) && s.batch <= 64 &&
        (s.channels == 64 || s.channels == 128 || s.channels == 192 || s.channels == 256) &&
        s.blocks == s.channels / 16 && s.hidden == s.channels * 2;
}

// A graph prefix ends at a residual boundary, before the next 3x3 filter.
static size_t prefix_bytes(Dimensions s, int blocks) {
    if (!blocks) return 0;
    size_t stem = (9 * s.planes + 1) * s.channels;
    size_t residual = (9 * s.channels + 1) * s.channels;
    return (stem + 2 * blocks * residual) * sizeof(float);
}

@interface SPWinograd : NSObject {
    int channels, layers, hidden, cells, tilesPerBoard;
    size_t stemBytes, kernelBytes;
    id<MTLComputePipelineState> stem, transform, multiply, inverse, heads;
    id<MTLBuffer> weights, kernels, scratch[3], transformed, products;
}
- (instancetype)initOn:(id<MTLDevice>)device queue:(id<MTLCommandQueue>)queue
                 shape:(Dimensions)s weights:(const char *)data source:(NSString *)source
                prefix:(int)prefix;
- (id<MTLBuffer>)features;
- (id<MTLCommandBuffer>)submit:(id<MTLCommandBuffer>)cmd input:(id<MTLBuffer>)input
                       output:(id<MTLBuffer>)output rows:(NSUInteger)rows;
@end

@implementation SPWinograd
- (instancetype)initOn:(id<MTLDevice>)device queue:(id<MTLCommandQueue>)queue
                 shape:(Dimensions)s weights:(const char *)data source:(NSString *)source
                prefix:(int)prefix {
    self = [super init];
    if (!self || !winograd_dimensions(s) || !source.length) return nil;
    channels = s.channels;
    if (prefix < 0 || prefix >= s.blocks) return nil;
    layers = (s.blocks - prefix) * 2;
    hidden = s.hidden;
    cells = s.height * s.width;
    tilesPerBoard = ((s.height + 3) / 4) * ((s.width + 3) / 4);
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{
        @"HEIGHT": @(s.height), @"WIDTH": @(s.width), @"PLANES": @(s.planes),
        @"ACTIONS": @(s.actions), @"CHANNELS": @(channels), @"HIDDEN": @(hidden)
    };
    opt.fastMathEnabled = NO;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:opt error:&error];
    if (!lib) {
        PyErr_Format(PyExc_RuntimeError, "Winograd shader: %s", error.localizedDescription.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> filters = pipeline(device, lib, @"filters", 128);
    stem = pipeline(device, lib, @"stem", 128);
    transform = pipeline(device, lib, @"transform", 128);
    multiply = pipeline(device, lib, @"multiply", 32);
    inverse = pipeline(device, lib, @"inverse", 128);
    heads = pipeline(device, lib, @"heads", hidden);
    if (!filters || !stem || !transform || !multiply || !inverse || !heads) return nil;

    // Only transform the suffix. The graph owns all preceding weights.
    size_t consumed = prefix_bytes(s, prefix);
    data += consumed;
    stemBytes = prefix ? 0 : (9 * s.planes + 1) * channels * sizeof(float);
    kernelBytes = 9 * channels * channels * sizeof(float);
    size_t boardBytes = s.batch * cells * channels * sizeof(float);
    size_t paddedTiles = (s.batch * tilesPerBoard + 15) / 16 * 16;
    size_t tileBytes = paddedTiles * 36 * channels * sizeof(float);
    const MTLResourceOptions gpu = MTLResourceStorageModePrivate;
    // A transfer can leave several versions serving games at once. Keep the
    // original 3x3 filters only until the transform finishes (72 MiB at XL).
    size_t biasBytes = channels * sizeof(float);
    size_t filterBytes = layers * (kernelBytes + biasBytes);
    size_t headBytes = parameter_bytes(s) - consumed - stemBytes - filterBytes;
    id<MTLBuffer> sourceFilters = [device newBufferWithBytes:data + stemBytes
        length:filterBytes options:MTLResourceStorageModeShared];
    weights = [device newBufferWithLength:stemBytes + layers * biasBytes + headBytes
        options:MTLResourceStorageModeShared];
    kernels = [device newBufferWithLength:4 * kernelBytes * layers options:gpu];
    for (int i = 0; i < 3; ++i)
        scratch[i] = [device newBufferWithLength:boardBytes
            options:(prefix && !i ? MTLResourceStorageModeShared : gpu)];
    transformed = [device newBufferWithLength:tileBytes options:gpu];
    products = [device newBufferWithLength:tileBytes options:gpu];
    if (!sourceFilters || !weights.contents || !kernels || !transformed || !products ||
        !scratch[0] || !scratch[1] || !scratch[2]) return nil;
    char *dest = weights.contents;
    memcpy(dest, data, stemBytes);
    for (int i = 0; i < layers; ++i) {
        const char *bias = data + stemBytes + i * (kernelBytes + biasBytes) + kernelBytes;
        memcpy(dest + stemBytes + i * biasBytes, bias, biasBytes);
    }
    memcpy(dest + stemBytes + layers * biasBytes, data + stemBytes + filterBytes, headBytes);

    // Transform only the frozen 3x3 kernels. The original FP32 stem, biases,
    // projections and all learner parameters stay in their ordinary format.
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return nil;
    [enc setComputePipelineState:filters];
    [enc setBuffer:sourceFilters offset:0 atIndex:0];
    [enc setBuffer:kernels offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(layers * channels * channels, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? self : nil;
}

- (id<MTLBuffer>)features { return scratch[0]; }
- (id<MTLCommandBuffer>)submit:(id<MTLCommandBuffer>)cmd input:(id<MTLBuffer>)input
                       output:(id<MTLBuffer>)output rows:(NSUInteger)rows {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return nil;
    MTLSize threads = MTLSizeMake(128, 1, 1);
    uint32_t tileCount = (uint32_t)(rows * tilesPerBoard);
    NSUInteger groups = (tileCount + 15) / 16;
    MTLSize padded = MTLSizeMake(groups * 16 * channels, 1, 1);
    MTLSize tiles = MTLSizeMake(tileCount * channels, 1, 1);
    // For a hybrid policy MPSGraph has already written scratch[0].
    if (stemBytes) {
        [enc setComputePipelineState:stem];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:weights offset:0 atIndex:1];
        [enc setBuffer:scratch[0] offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rows * cells * channels / 4, 1, 1) threadsPerThreadgroup:threads];
    }
    size_t offset = stemBytes;
    for (int i = 0; i < layers; ++i) {
        [enc setComputePipelineState:transform];
        [enc setBuffer:scratch[i % 3] offset:0 atIndex:0];
        [enc setBuffer:transformed offset:0 atIndex:1];
        [enc setBytes:&tileCount length:sizeof tileCount atIndex:2];
        [enc dispatchThreads:padded threadsPerThreadgroup:threads];

        [enc setComputePipelineState:multiply];
        [enc setBuffer:transformed offset:0 atIndex:0];
        [enc setBuffer:kernels offset:i * 4 * kernelBytes atIndex:1];
        [enc setBuffer:products offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(channels / 32, groups, 36)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Three buffers keep the residual input alive across both convolutions.
        [enc setComputePipelineState:inverse];
        [enc setBuffer:products offset:0 atIndex:0];
        [enc setBuffer:scratch[(i + 1) % 3] offset:0 atIndex:1];
        [enc setBuffer:weights offset:offset atIndex:2];
        [enc setBuffer:(i % 2 ? scratch[(i + 2) % 3] : nil) offset:0 atIndex:3];
        [enc dispatchThreads:tiles threadsPerThreadgroup:threads];
        offset += channels * sizeof(float);
    }
    [enc setComputePipelineState:heads];
    [enc setBuffer:scratch[layers % 3] offset:0 atIndex:0];
    [enc setBuffer:weights offset:offset atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(hidden, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    return cmd;
}
@end

typedef MPSGraphTensor Tensor;
typedef enum { GRAPH, PREVIEW, HALF_STACK, WINOGRAD, HYBRID } PolicyKind;

API_AVAILABLE(macos(13.0))
@interface SPFrozenBoardPolicy : NSObject {
    BOOL busy;
    SPHalfStack *stack;
    SPWinograd *winograd;
    int prefixBlocks;
    NSUInteger rows;
    Dimensions layout;
    // Creation order matches packed bytes, unlike executable.feedTensors.
    NSMutableArray<id<MTLBuffer>> *parameters;
    MPSGraph *graph;
    MPSGraphConvolution2DOpDescriptor *convDescriptor;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> input, output;
    // Both submissions use the same serial queue and tracked scratch buffers.
    // Only the CPU-visible buffers must be distinct until each readback.
    id<MTLBuffer> alternateInput, alternateOutput;
    id<MTLCommandBuffer> pending[2];
    Py_ssize_t resultLengths[2];
    unsigned first, count;
    MPSGraphExecutable *executable;
    NSArray<MPSGraphTensorData *> *inputs, *outputs;
    // The following objects exist only while building the graph.
    NSMutableDictionary *shapes, *feeds;
    const char *cursor, *end;
}
- (instancetype)initWithDimensions:(Dimensions)s weights:(const char *)data
                             kind:(PolicyKind)kind shader:(NSString *)shader;
- (BOOL)canRetire;
- (BOOL)canLoad:(Dimensions)s;
- (void)reload:(const char *)data;
- (PyObject *)predict:(PyObject *)boards during:(PyObject *)during;
- (PyObject *)queuedPrediction:(PyObject *)boards;
@end

@implementation SPFrozenBoardPolicy

// Use placeholders even for the weights so changing snapshots does not
// hard-code trained parameter values into the compiled graph.
- (Tensor *)feed:(MPSShape *)shape buffer:(id<MTLBuffer>)buffer {
    if (!buffer) [NSException raise:NSMallocException format:@"Cannot allocate Metal buffer"];
    Tensor *key = [graph placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensorData *data = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer
        shape:shape dataType:MPSDataTypeFloat32];
    if (!key || !data) [NSException raise:NSMallocException format:@"Cannot create input tensor"];
    shapes[key] = [[MPSGraphShapedType alloc] initWithShape:shape dataType:MPSDataTypeFloat32];
    feeds[key] = data;
    return key;
}

- (Tensor *)parameter:(MPSShape *)shape {
    size_t bytes = sizeof(float);
    for (NSNumber *d in shape) bytes *= d.unsignedLongValue;
    if (bytes > (size_t)(end - cursor)) {
        [NSException raise:NSInvalidArgumentException format:@"Parameter shape mismatch"];
    }
    id<MTLBuffer> buffer = [device newBufferWithBytes:cursor length:bytes
        options:MTLResourceStorageModeShared];
    if (parameters) {
        if (!buffer.contents || buffer.length != bytes) {
            [NSException raise:NSInvalidArgumentException format:@"Unexpected Metal storage"];
        }
        [parameters addObject:buffer];
    }
    cursor += bytes;
    return [self feed:shape buffer:buffer];
}

- (Tensor *)convolve:(Tensor *)x from:(int)c to:(int)f kernel:(int)k {
    Tensor *weight = [self parameter:@[@(k), @(k), @(c), @(f)]];
    Tensor *bias = [self parameter:@[@(f)]];
    Tensor *y = [graph convolution2DWithSourceTensor:x weightsTensor:weight
        descriptor:convDescriptor name:nil];
    return [graph additionWithPrimaryTensor:y secondaryTensor:bias name:nil];
}

- (Tensor *)linear:(Tensor *)x from:(int)c to:(int)f {
    Tensor *weight = [self parameter:@[@(c), @(f)]];
    Tensor *bias = [self parameter:@[@(f)]];
    Tensor *y = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:weight name:nil];
    return [graph additionWithPrimaryTensor:y secondaryTensor:bias name:nil];
}

- (Tensor *)network:(Tensor *)x dimensions:(Dimensions)s {
    int f = s.channels, cells = s.height * s.width;
    Tensor *y = [graph reLUWithTensor:[self convolve:x from:s.planes to:f kernel:3] name:nil];
    int blocks = prefixBlocks ? prefixBlocks : s.blocks;
    for (int i = 0; i < blocks; ++i) {
        Tensor *mid = [graph reLUWithTensor:[self convolve:y from:f to:f kernel:3] name:nil];
        Tensor *skip = [self convolve:mid from:f to:f kernel:3];
        y = [graph additionWithPrimaryTensor:skip secondaryTensor:y name:nil];
        y = [graph reLUWithTensor:y name:nil];
    }
    if (prefixBlocks) return y;
    Tensor *both = [graph reLUWithTensor:[self convolve:y from:f to:3 kernel:1] name:nil];
    Tensor *p = [graph sliceTensor:both dimension:3 start:0 length:2 name:nil];
    Tensor *v = [graph sliceTensor:both dimension:3 start:2 length:1 name:nil];
    p = [graph reshapeTensor:p withShape:@[@(s.batch), @(2 * cells)] name:nil];
    v = [graph reshapeTensor:v withShape:@[@(s.batch), @(cells)] name:nil];
    p = [self linear:p from:2 * cells to:s.actions];
    v = [graph reLUWithTensor:[self linear:v from:cells to:s.hidden] name:nil];
    v = [graph tanhWithTensor:[self linear:v from:s.hidden to:1] name:nil];
    return [graph concatTensors:@[p, v] dimension:1 name:nil];
}

- (instancetype)initWithDimensions:(Dimensions)s weights:(const char *)data
                             kind:(PolicyKind)kind shader:(NSString *)shader {
    self = [super init];
    if (!self) return nil;
    device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory) return nil;
    queue = [device newCommandQueue];
    MPSShape *inShape = @[@(s.batch), @(s.height), @(s.width), @(s.planes)];
    MPSShape *outShape = @[@(s.batch), @(s.actions + 1)];
    size_t inBytes = sizeof(float) * s.batch * s.height * s.width * s.planes;
    size_t outBytes = sizeof(float) * s.batch * (s.actions + 1);
    input = [device newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
    output = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
    if (!queue || !input.contents || !output.contents) return nil;
    if (kind == WINOGRAD || kind == HYBRID) {
        layout = s;
        // Keep early rounding errors from propagating through the whole stack.
        // Leave at least two blocks to accelerate on eligible networks.
        if (kind == HYBRID) prefixBlocks = MAX(6, s.blocks / 2 + 1);
        winograd = [[SPWinograd alloc] initOn:device queue:queue shape:s weights:data
                                     source:shader prefix:prefixBlocks];
        if (!winograd || !prefixBlocks) return winograd ? self : nil;
        outShape = @[@(s.batch), @(s.height), @(s.width), @(s.channels)];
    }
    if (kind == HALF_STACK) {
        stack = [[SPHalfStack alloc] initOn:device shape:s weights:data source:shader];
        return stack ? self : nil;
    }
    graph = [MPSGraph new];
    shapes = [NSMutableDictionary dictionary];
    feeds = [NSMutableDictionary dictionary];
    convDescriptor = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
        dilationRateInX:1 dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME
        dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    if (!graph || !convDescriptor) return nil;
    Tensor *x = [self feed:inShape buffer:input];
    if (kind == PREVIEW) {
        layout = s;
        parameters = [NSMutableArray arrayWithCapacity:14];
        if (!parameters) return nil;
    }
    cursor = data;
    end = data + (prefixBlocks ? prefix_bytes(s, prefixBlocks) : parameter_bytes(s));
    Tensor *result = [self network:x dimensions:s];
    if (!result || cursor != end) return nil;
    cursor = end = NULL;  // All weights are now copied into owned Metal buffers.

    MPSGraphCompilationDescriptor *opt = [MPSGraphCompilationDescriptor new];
    opt.optimizationLevel = MPSGraphOptimizationLevel1;
    executable = [graph compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
        feeds:shapes targetTensors:@[result] targetOperations:nil compilationDescriptor:opt];
    if (!executable || executable.feedTensors.count != shapes.count) return nil;
    NSMutableArray *ordered = [NSMutableArray array];
    for (Tensor *t in executable.feedTensors) [ordered addObject:feeds[t]];
    inputs = ordered;
    id<MTLBuffer> destination = prefixBlocks ? [winograd features] : output;
    MPSGraphTensorData *target = [[MPSGraphTensorData alloc] initWithMTLBuffer:destination
        shape:outShape dataType:MPSDataTypeFloat32];
    if (!target) return nil;
    outputs = @[target];
    feeds = shapes = nil;
    return self;
}

- (BOOL)canRetire {
    return !busy && parameters.count == 14;
}

// Preflight the entire destination before overwriting a single byte.
- (BOOL)canLoad:(Dimensions)s {
    if (![self canRetire] || s.batch != layout.batch || s.height != layout.height ||
        s.width != layout.width || s.planes != layout.planes || s.actions != layout.actions ||
        s.channels != layout.channels || s.blocks != layout.blocks || s.hidden != layout.hidden)
        return NO;
    size_t left = parameter_bytes(s);
    for (id<MTLBuffer> buffer in parameters) {
        if (!buffer.contents || buffer.length > left) return NO;
        left -= buffer.length;
    }
    return left == 0;
}

- (void)reload:(const char *)data {
    for (id<MTLBuffer> buffer in parameters) {
        memcpy(buffer.contents, data, buffer.length);
        data += buffer.length;
    }
}

- (BOOL)execute {
    if (winograd) {
        id<MTLCommandBuffer> cmd;
        if (prefixBlocks) {
            // Keep the intermediate tensor on the GPU. Use the wrapper even
            // if MPSGraph continues encoding on a new command buffer.
            MPSCommandBuffer *buffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
            if (!buffer || [executable encodeToCommandBuffer:buffer inputsArray:inputs
                resultsArray:outputs executionDescriptor:nil].count != 1) return NO;
            cmd = buffer;
        } else {
            cmd = [queue commandBuffer];
        }
        cmd = [winograd submit:cmd input:input output:output rows:rows];
        if (!cmd) return NO;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
    if (stack) return [stack run:queue input:input output:output];
    NSArray *results = [executable runWithMTLCommandQueue:queue inputsArray:inputs
        resultsArray:outputs executionDescriptor:nil];
    return results.count == 1;
}

- (NSUInteger)boardCount:(NSUInteger)length {
    size_t boardBytes = input.length / layout.batch;
    if (!length || length > input.length || length % boardBytes) {
        PyErr_SetString(PyExc_ValueError, "Expected a positive batch of complete boards.");
        return 0;
    }
    return length / boardBytes;
}

- (id<MTLCommandBuffer>)finishFirst {
    id<MTLCommandBuffer> cmd = pending[first];
    [cmd waitUntilCompleted];
    pending[first] = nil;
    first ^= 1;
    --count;
    return cmd;
}

- (PyObject *)queuedPrediction:(PyObject *)boards {
    if (!winograd || prefixBlocks || busy) {
        PyErr_SetString(PyExc_ValueError, "Expected a Winograd policy outside a callback.");
        return NULL;
    }
    if (boards == Py_None) {
        // An interrupted search must never leave the next caller a stale reply.
        while (count) [self finishFirst];
        Py_RETURN_NONE;
    }
    if (!boards) {
        if (!count) {
            PyErr_SetString(PyExc_ValueError, "No pending Winograd prediction.");
            return NULL;
        }
        unsigned slot = first;
        if ([self finishFirst].status != MTLCommandBufferStatusCompleted) {
            PyErr_SetString(PyExc_RuntimeError, "Queued Winograd prediction failed.");
            return NULL;
        }
        id<MTLBuffer> result = slot ? alternateOutput : output;
        return PyBytes_FromStringAndSize(result.contents, resultLengths[slot]);
    }
    if (count == 2) {
        PyErr_SetString(PyExc_ValueError, "Both Winograd buffers are pending.");
        return NULL;
    }
    NSUInteger length = (NSUInteger)PyBytes_Size(boards);
    NSUInteger n = [self boardCount:length];
    if (!n) return NULL;
    unsigned slot = (first + count) % 2;
    if (slot && !alternateInput) {
        alternateInput = [device newBufferWithLength:input.length options:MTLResourceStorageModeShared];
        alternateOutput = [device newBufferWithLength:output.length options:MTLResourceStorageModeShared];
        if (!alternateInput.contents || !alternateOutput.contents) {
            alternateInput = alternateOutput = nil;
            PyErr_SetString(PyExc_RuntimeError, "Cannot allocate Winograd buffers.");
            return NULL;
        }
    }
    id<MTLBuffer> src = slot ? alternateInput : input;
    id<MTLBuffer> dst = slot ? alternateOutput : output;
    memcpy(src.contents, PyBytes_AsString(boards), length);
    pending[slot] = [winograd submit:[queue commandBuffer] input:src output:dst rows:n];
    if (!pending[slot]) {
        PyErr_SetString(PyExc_RuntimeError, "Cannot submit Winograd prediction.");
        return NULL;
    }
    resultLengths[slot] = n * (layout.actions + 1) * sizeof(float);
    ++count;
    Py_RETURN_NONE;
}

- (PyObject *)predict:(PyObject *)boards during:(PyObject *)during {
    if (during && parameters) {
        PyErr_SetString(PyExc_ValueError, "Preview handles are synchronous only.");
        return NULL;
    }
    if (busy || count) {
        PyErr_SetString(PyExc_ValueError, "This policy already has a pending batch.");
        return NULL;
    }
    NSUInteger length = (NSUInteger)PyBytes_Size(boards);
    if (winograd) {
        rows = [self boardCount:length];
        if (!rows) return NULL;
    } else if (length != input.length) {
        PyErr_SetString(PyExc_ValueError, "Expected exactly one full NHWC float32 batch.");
        return NULL;
    }
    Py_ssize_t resultBytes = winograd ? rows * (layout.actions + 1) * sizeof(float) : output.length;
    memcpy(input.contents, PyBytes_AsString(boards), length);
    // The prefix graph has a fixed input width. The suffix uses only live rows.
    if (prefixBlocks && length < input.length)
        memset((char *)input.contents + length, 0, input.length - length);
    if (during) {
        // Keep the entire prediction (including command encoding) off the actor
        // thread. Shared storage belongs to this capsule and cannot be reused
        // until we join here, including on exceptions from the second policy.
        __block BOOL ok = NO;
        dispatch_group_t work = dispatch_group_create();
        dispatch_group_async(work, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                @try {
                    ok = [self execute];
                } @catch (NSException *exception) {
                    ok = NO;
                }
            }
        });
        busy = YES;
        BOOL success;
        @try {
            PyObject *value = PyObject_CallNoArgs(during);
            success = value != NULL;
            Py_XDECREF(value);
        } @finally {
            dispatch_group_wait(work, DISPATCH_TIME_FOREVER);
            busy = NO;
        }
        if (!success) return NULL;
        if (!ok) {
            PyErr_SetString(PyExc_RuntimeError, "Concurrent Metal policy prediction failed.");
            return NULL;
        }
        return PyBytes_FromStringAndSize(output.contents, resultBytes);
    }
    if (![self execute]) {
        PyErr_SetString(PyExc_RuntimeError, "Metal returned no predictions.");
        return NULL;
    }
    return PyBytes_FromStringAndSize(output.contents, resultBytes);
}
@end

static void destroy(PyObject *capsule) {
    @autoreleasepool {
        // Each live, retired or spent alias owns one ARC retain until collected.
        void *ptr = PyCapsule_GetPointer(capsule, PyCapsule_GetName(capsule));
        if (ptr) (void)CFBridgingRelease(ptr);
    }
}

static PyObject *new_handle(id net, const char *name) {
    void *ptr = (__bridge_retained void *)net;
    PyObject *capsule = PyCapsule_New(ptr, name, destroy);
    if (!capsule) (void)CFBridgingRelease(ptr);
    return capsule;
}

static PyObject *make_policy(PyObject *args, PolicyKind kind) {
    BOOL preview = kind == PREVIEW;
    BOOL custom = kind == HALF_STACK || kind == WINOGRAD || kind == HYBRID;
    Dimensions s;
    PyObject *weights, *source = NULL;
    const char *format = custom ? "iiiiiiiiSS:create_stack" : "iiiiiiiiS:create";
    if (!PyArg_ParseTuple(args, format, &s.batch, &s.height, &s.width, &s.planes,
                          &s.actions, &s.channels, &s.blocks, &s.hidden, &weights, &source)) return NULL;
    if (!valid_dimensions(s) || (preview && !preview_dimensions(s)) ||
        (kind == HALF_STACK && !large_dimensions(s)) ||
        ((kind == WINOGRAD || kind == HYBRID) && !winograd_dimensions(s)) ||
        (kind == HYBRID && s.blocks < 8)) {
        PyErr_SetString(PyExc_ValueError, "Unsupported Metal board policy dimensions.");
        return NULL;
    }
    if (PyBytes_Size(weights) != (Py_ssize_t)parameter_bytes(s)) {
        PyErr_SetString(PyExc_ValueError, "Wrong number of float32 model bytes.");
        return NULL;
    }
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                NSString *shader = nil;
                if (custom) {
                    shader = [[NSString alloc] initWithBytes:PyBytes_AsString(source)
                        length:PyBytes_Size(source) encoding:NSUTF8StringEncoding];
                    if (!shader.length) {
                        PyErr_SetString(PyExc_ValueError, "Expected Metal shader source.");
                        return NULL;
                    }
                }
                SPFrozenBoardPolicy *net = [[SPFrozenBoardPolicy alloc]
                    initWithDimensions:s weights:PyBytes_AsString(weights) kind:kind shader:shader];
                if (net) return new_handle(net, CAPSULE);
                if (PyErr_Occurred()) return NULL;
            } @catch (NSException *exception) {
                PyErr_SetString(PyExc_RuntimeError, "Metal could not compile the board policy.");
                return NULL;
            }
        }
        PyErr_SetString(PyExc_RuntimeError, "An Apple silicon GPU and macOS 13 or later are required.");
        return NULL;
    }
}

static PyObject *create(PyObject *self, PyObject *args) {
    return make_policy(args, GRAPH);
}

static PyObject *create_fp16(PyObject *self, PyObject *args) {
    return make_policy(args, HALF_STACK);
}

static PyObject *create_winograd(PyObject *self, PyObject *args) {
    return make_policy(args, WINOGRAD);
}

static PyObject *create_hybrid(PyObject *self, PyObject *args) {
    return make_policy(args, HYBRID);
}

static PyObject *create_preview(PyObject *self, PyObject *args) {
    return make_policy(args, PREVIEW);
}

// All calls below and the synchronous preview prediction hold the GIL.
// Invalidate the entire old capsule, including every Python alias. Create a
// distinct single-use ticket, then a distinct active capsule. Never revive one.
static PyObject *handoff(PyObject *capsule, Dimensions s, PyObject *weights) {
    void *ptr = PyCapsule_GetPointer(capsule, weights ? RETIRED : CAPSULE);
    if (!ptr) return NULL;
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                SPFrozenBoardPolicy *net = (__bridge SPFrozenBoardPolicy *)ptr;
                if (weights ? ![net canLoad:s] : ![net canRetire]) {
                    PyErr_SetString(PyExc_ValueError, "Ineligible preview policy or layout.");
                    return NULL;
                }
                if (PyCapsule_SetName(capsule, SPENT) < 0) return NULL;
                if (weights) [net reload:PyBytes_AsString(weights)];
                return new_handle(net, weights ? CAPSULE : RETIRED);
            } @catch (NSException *exception) {
                PyErr_SetString(PyExc_RuntimeError, "Metal preview handoff failed.");
                return NULL;
            }
        }
        PyErr_SetString(PyExc_RuntimeError, "Metal preview needs macOS 13 or later.");
        return NULL;
    }
}

static PyObject *retire_preview(PyObject *self, PyObject *capsule) {
    return handoff(capsule, (Dimensions){0}, NULL);
}

static PyObject *retarget_preview(PyObject *self, PyObject *args) {
    Dimensions s;
    PyObject *capsule, *weights;
    if (!PyArg_ParseTuple(args, "OiiiiiiiiS:_retarget_preview", &capsule, &s.batch, &s.height,
                          &s.width, &s.planes, &s.actions, &s.channels, &s.blocks, &s.hidden,
                          &weights)) return NULL;
    if (!preview_dimensions(s) || PyBytes_Size(weights) != (Py_ssize_t)parameter_bytes(s)) {
        PyErr_SetString(PyExc_ValueError, "Invalid preview dimensions or weights.");
        return NULL;
    }
    return handoff(capsule, s, weights);
}

static PyObject *predict(PyObject *self, PyObject *args) {
    PyObject *capsule, *boards, *during = NULL;
    if (!PyArg_ParseTuple(args, "OS|O:predict", &capsule, &boards, &during)) return NULL;
    if (during && !PyCallable_Check(during)) {
        PyErr_SetString(PyExc_TypeError, "Expected a callable.");
        return NULL;
    }
    void *ptr = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!ptr) return NULL;
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                SPFrozenBoardPolicy *net = (__bridge SPFrozenBoardPolicy *)ptr;
                return [net predict:boards during:during];
            } @catch (NSException *exception) {
                PyErr_SetString(PyExc_RuntimeError, "Metal board policy prediction failed.");
                return NULL;
            }
        }
        PyErr_SetString(PyExc_RuntimeError, "Metal inference needs macOS 13 or later.");
        return NULL;
    }
}

static PyObject *queue_winograd(PyObject *self, PyObject *args) {
    PyObject *capsule, *boards = NULL;
    if (!PyArg_ParseTuple(args, "O|O:_queue_winograd", &capsule, &boards)) return NULL;
    if (boards && boards != Py_None && !PyBytes_Check(boards)) {
        PyErr_SetString(PyExc_TypeError, "Expected board bytes or None.");
        return NULL;
    }
    void *ptr = PyCapsule_GetPointer(capsule, CAPSULE);
    if (!ptr) return NULL;
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                SPFrozenBoardPolicy *net = (__bridge SPFrozenBoardPolicy *)ptr;
                return [net queuedPrediction:boards];
            } @catch (NSException *exception) {
                PyErr_SetString(PyExc_RuntimeError, "Metal prediction queue failed.");
                return NULL;
            }
        }
        PyErr_SetString(PyExc_RuntimeError, "Metal inference needs macOS 13 or later.");
        return NULL;
    }
}

static PyMethodDef methods[] = {
    {"_queue_winograd", queue_winograd, METH_VARARGS,
        "Submit board bytes, read the oldest prediction with no argument, or drain with None."},
    {"_create_hybrid", create_hybrid, METH_VARARGS, "Build an FP32 graph and Winograd policy."},
    {"_create_winograd", create_winograd, METH_VARARGS, "Build an FP32 Winograd board stack."},
    {"_create_fp16", create_fp16, METH_VARARGS, "Build the Large FP16 residual stack."},
    {"_create_preview", create_preview, METH_VARARGS, "Build an isolated synchronous policy."},
    {"_retire_preview", retire_preview, METH_O, "Retire an active preview into a ticket."},
    {"_retarget_preview", retarget_preview, METH_VARARGS, "Consume a ticket with new weights."},
    {"create", create, METH_VARARGS, "Build one immutable Metal board policy from FP32 bytes."},
    {"predict", predict, METH_VARARGS, "Predict a full NHWC batch and return policy/value bytes."},
    {"predict_during", predict, METH_VARARGS, "Run a callback during prediction on this policy."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_metal", NULL, -1, methods};
PyMODINIT_FUNC PyInit__metal(void) { return PyModule_Create(&module); }
