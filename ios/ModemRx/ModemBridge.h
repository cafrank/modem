// Objective-C face of the C++ decoder (core/modem_core.hpp), so Swift can
// call it. No C++ in this header.
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface MDMVideoStatus : NSObject
@property(nonatomic) BOOL seen;        // a bright four-sided outline is in view
@property(nonatomic) BOOL framed;      // ...and it checked out as the sender's frame
@property(nonatomic) BOOL done;
@property(nonatomic) BOOL failed;      // everything arrived but the SHA-256 did not match
@property(nonatomic) NSInteger good;   // bands read in this image
@property(nonatomic) NSInteger bands;  // bands expected
@property(nonatomic) NSInteger have;   // blocks received
@property(nonatomic) NSInteger need;   // blocks needed
@property(nonatomic) NSInteger cellsWide;
@property(nonatomic) NSInteger cellsHigh;
@property(nonatomic) NSInteger colors;
@property(nonatomic) NSInteger imageWidth;
@property(nonatomic) NSInteger imageHeight;
/// Corner 0-3 of the outline, in image pixels. Only meaningful when `seen`.
- (CGPoint)cornerAtIndex:(NSInteger)index NS_SWIFT_NAME(corner(_:));
@end

@interface MDMVideoReceiver : NSObject
/// One camera image, pixel format 32BGRA. Call from one thread at a time.
- (MDMVideoStatus *)feedPixelBuffer:(CVPixelBufferRef)pixelBuffer NS_SWIFT_NAME(feed(pixelBuffer:));
/// The received bytes, once `done`.
- (nullable NSData *)resultData NS_SWIFT_NAME(resultData());
- (NSInteger)bytesFixed NS_SWIFT_NAME(bytesFixed());
- (void)reset;
@end

@interface MDMAudioStatus : NSObject
@property(nonatomic) NSInteger have;   // frames received
@property(nonatomic) NSInteger need;   // frames needed
@property(nonatomic) NSInteger misses; // sync hits that did not decode
@property(nonatomic) BOOL robust;
@property(nonatomic) double level;     // RMS of the latest samples, 0..1
@property(nonatomic) BOOL done;
@property(nonatomic) BOOL failed;
@end

@interface MDMAudioReceiver : NSObject
/// 48 kHz mono samples. Call from one thread at a time.
- (MDMAudioStatus *)feedSamples:(const float *)samples count:(NSInteger)count NS_SWIFT_NAME(feed(samples:count:));
- (nullable NSData *)resultData NS_SWIFT_NAME(resultData());
- (NSInteger)bytesFixed NS_SWIFT_NAME(bytesFixed());
- (void)reset;
@end

NS_ASSUME_NONNULL_END
