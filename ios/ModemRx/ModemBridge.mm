// OpenCV headers must come before Apple's: both define names like NO and MIN.
#include "modem_core.hpp"
#include <opencv2/imgproc.hpp>

#import "ModemBridge.h"

#include <memory>

@interface MDMVideoStatus ()
- (void)setCorner:(CGPoint)point atIndex:(NSInteger)index;
@end

@implementation MDMVideoStatus {
    CGPoint _corners[4];
}
- (void)setCorner:(CGPoint)point atIndex:(NSInteger)index {
    if (index >= 0 && index < 4) _corners[index] = point;
}
- (CGPoint)cornerAtIndex:(NSInteger)index {
    return (index >= 0 && index < 4) ? _corners[index] : CGPointZero;
}
@end

@implementation MDMVideoReceiver {
    std::unique_ptr<modem::VideoReceiver> _rx;
    cv::Mat _bgr;
}

- (instancetype)init {
    if ((self = [super init])) _rx = std::make_unique<modem::VideoReceiver>();
    return self;
}

- (void)reset {
    _rx = std::make_unique<modem::VideoReceiver>();
}

- (MDMVideoStatus *)feedPixelBuffer:(CVPixelBufferRef)pixelBuffer {
    MDMVideoStatus *out = [MDMVideoStatus new];
    CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    int width = (int)CVPixelBufferGetWidth(pixelBuffer);
    int height = (int)CVPixelBufferGetHeight(pixelBuffer);
    void *base = CVPixelBufferGetBaseAddress(pixelBuffer);
    modem::VideoStatus s;
    if (base && CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA) {
        cv::Mat bgra(height, width, CV_8UC4, base, CVPixelBufferGetBytesPerRow(pixelBuffer));
        cv::cvtColor(bgra, _bgr, cv::COLOR_BGRA2BGR);
        s = _rx->feed(_bgr);
    }
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    out.seen = s.seen;
    out.framed = s.framed;
    out.done = s.done;
    out.failed = s.failed;
    out.good = s.good;
    out.bands = s.bands;
    out.have = s.have;
    out.need = s.need;
    out.cellsWide = s.cells_w;
    out.cellsHigh = s.cells_h;
    out.colors = s.colors;
    out.imageWidth = width;
    out.imageHeight = height;
    for (int i = 0; i < 4; i++) [out setCorner:CGPointMake(s.quad[2 * i], s.quad[2 * i + 1]) atIndex:i];
    return out;
}

- (NSData *)resultData {
    if (!_rx->done()) return nil;
    const std::vector<uint8_t> &r = _rx->result();
    return [NSData dataWithBytes:r.data() length:r.size()];
}

- (NSInteger)bytesFixed {
    return _rx->bytes_fixed();
}
@end

@implementation MDMAudioStatus
@end

@implementation MDMAudioReceiver {
    std::unique_ptr<modem::AudioReceiver> _rx;
}

- (instancetype)init {
    if ((self = [super init])) _rx = std::make_unique<modem::AudioReceiver>();
    return self;
}

- (void)reset {
    _rx = std::make_unique<modem::AudioReceiver>();
}

- (MDMAudioStatus *)feedSamples:(const float *)samples count:(NSInteger)count {
    modem::AudioStatus s = _rx->feed(samples, (size_t)MAX(count, 0));
    MDMAudioStatus *out = [MDMAudioStatus new];
    out.have = s.have;
    out.need = s.need;
    out.misses = s.failed;
    out.robust = s.robust;
    out.level = s.level;
    out.done = s.done;
    out.failed = s.failed_hash;
    return out;
}

- (NSData *)resultData {
    if (!_rx->done()) return nil;
    const std::vector<uint8_t> &r = _rx->result();
    return [NSData dataWithBytes:r.data() length:r.size()];
}

- (NSInteger)bytesFixed {
    return _rx->bytes_fixed();
}
@end
