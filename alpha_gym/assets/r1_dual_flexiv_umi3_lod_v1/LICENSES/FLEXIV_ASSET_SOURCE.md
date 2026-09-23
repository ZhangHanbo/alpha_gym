# Flexiv Rizon 4 / Rizon 4R visual assets

The Rizon 4 visual and collision meshes are from the official Flexiv ROS
description package:

- Upstream: https://github.com/flexivrobotics/flexiv_ros
- Upstream revision: `959774b0adb2d87ae6ca0cfac3e10b4ba18304cf`
- Upstream directory: `flexiv_description/meshes/rizon4`
- Upstream license: Apache License 2.0 (see `LICENSE` in this directory)

`flexiv_Rizon4_kinematics.urdf` is the standalone Rizon 4 kinematics description
used by this module. Its mesh references are resolved to the vendored Rizon 4
assets below. The web viewer uses the official OBJ visual meshes; STL collision
meshes are retained for traceability and future collision display.

The right arm is not a rotated copy of that model. Its official mirrored
kinematics and right-specific meshes come from Flexiv RDK:

- Upstream: https://github.com/flexivrobotics/flexiv_rdk
- Upstream revision: `72cc00a137d7dd18816ee5676cc94b630061709b`
- Upstream directory: `resources`
- Vendored URDF SHA-256: `40efa19fc4414179fd0e598a15f2901dc7ad9b14c3620598c3e380caa4766fb4`
- Vendored `meshes/Rizon4R` SHA-256 manifest: `9034fbc1efb5911e7c90ec66bbbaeb007be12d37eca5c5103056576001b0af04`

`flexiv_Rizon4R_kinematics.urdf` and the complete `meshes/Rizon4R` directory
are stored in this control-panel module. The viewer loads separate URDF models
and separate mesh maps for the left Rizon 4 and right Rizon 4R, so shared
basenames cannot cause one model to impersonate the other.

The Three.js runtime and loaders in `static/vendor` are Three.js version
0.160.0, distributed under the MIT license. Their license is recorded in
`static/vendor/THREE_LICENSE.txt`.
