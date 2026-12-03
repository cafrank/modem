# Modem receiver for iPad

A native iPad app that receives what `modem.py` sends: the colour grid
through the camera, or the sound through the microphone. It only receives.

    sender (any computer)                      iPad
    tar czf - dir | python modem.py -e --video     ->  Video mode
    tar czf - dir | python modem.py -e             ->  Audio mode

When everything has arrived and its SHA-256 matches, the app offers the
file to save or share (`received-<time>.tgz` if it is gzip, else `.bin`).

## Layout

- `core/` is the decoder in portable C++17 + OpenCV, a port of the
  receiving half of `modem.py`. No iOS code in it.
- `ModemRx/` is the app: `ModemBridge` (Objective-C++) wraps the core for
  Swift; the Swift files run the camera, microphone and screen.
- `project.yml` describes the Xcode project for XcodeGen. OpenCV 4.13.0
  comes in as a Swift package (`yeatse/opencv-spm`, a prebuilt
  `opencv2.xcframework`).

## Build

On a Mac with Xcode:

    brew install xcodegen
    cd ios
    xcodegen generate
    open ModemRx.xcodeproj

In Xcode: select the ModemRx target, Signing & Capabilities, choose your
Team, and change the bundle identifier if Xcode says it is taken. Plug in
the iPad, pick it as the run destination, and Run. The first build
downloads OpenCV (a few hundred MB).

With a free Apple account the installed app stops opening after 7 days;
Run it again from Xcode to renew.

If the Swift package cannot be fetched, OpenCV's own script builds the
same framework (slow): `python opencv/platforms/apple/build_xcframework.py
--out ./build_xcframework`, then drag `opencv2.xcframework` into the
target and remove the package from `project.yml`.

## Use

Hold the iPad in landscape with the camera facing the sender's screen.
The outline is green when data is being read and amber when the frame is
seen but not readable; the line at the top says what to change. The
slider is the camera's digital zoom. The iPad may be at any rotation
relative to the screen.

For audio, switch to Audio and start the sender. If it stalls short of
100%, run the same sender command again: missing frames are filled in.

## Testing the core without an iPad

`core/test_main.cpp` builds the same decoder as a command-line program:

    g++ -std=c++17 -O2 core/modem_core.cpp core/test_main.cpp -o test_main \
        $(pkg-config --cflags --libs opencv4)
    ./test_main video DIR out.bin      # DIR/0000.png, 0001.png, ... camera images
    ./test_main audio in.wav out.bin   # 16-bit 48 kHz mono, e.g. modem.py -e --wav
    ./test_main mask GEN PID KG        # a packet mask, to compare with modem.py

It needs OpenCV 4.7 or later (for the ArUco detector in `objdetect`).

## Keeping in step with modem.py

The protocol lives in `modem.py`. Anything that changes what is on the
screen or in the sound (layout sizes, markers, headers, Reed-Solomon
strength, the fountain code's random masks) has to be changed in
`core/modem_core.cpp` too. `packet_mask` reproduces Python's
`random.Random(seed).getrandbits(k)` exactly and must keep doing so.
