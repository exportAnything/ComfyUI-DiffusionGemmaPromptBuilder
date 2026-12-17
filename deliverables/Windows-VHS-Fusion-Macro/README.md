# VHS Classic for DaVinci Resolve 20 (Windows, Free)

This is an original VHS-style approximation built as a Fusion macro from Resolve's built-in Brightness/Contrast, Blur, and Film Grain tools. It runs in the Free edition and does not require a Studio-only DCTL. It is not a direct port of Paperwolf's proprietary effect.

The supplied DMG contains Paperwolf Studio 0.4.5, the macOS plugin manager. It does not contain the installed VHS effect or its source code, so its original implementation cannot be converted from that disk image.

## Install

The effect file is installed here:

`%AppData%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Templates\Edit\Effects\VHS Classic.setting`

Restart DaVinci Resolve so it reloads the template. In the Edit page, find **VHS Classic** in Effects Library → Toolbox → Effects and drag it onto a clip or adjustment clip. To install it on another Windows Resolve 20 system, copy the included `.setting` file to the same folder and restart Resolve.

## Controls

- **Tape Softness** adds a subtle blur.
- **Tape Contrast** adjusts contrast.
- **Color Fade** reduces saturation for a faded tape look.
- **Tape Noise** adds monochrome film grain.

The macro passes the source image directly through this chain and has been checked with the Fusion viewer before installation.
