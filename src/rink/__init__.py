"""Rink calibration: map camera pixels to a top-down NHL rink, in meters.

- :mod:`rink.geometry` is the NHL rink template: named landmarks (faceoff dots, line/boards
  intersections, goal posts, ...) and the painted markings as polylines, for drawing and fitting.
- :mod:`rink.calibrate` fits a camera model (radial lens distortion + homography) to clicked
  landmark/pixel pairs and maps points both ways (:class:`rink.calibrate.RinkCalibration`).
- :mod:`rink.draw` renders the 2D rink and overlays the fitted template on a camera frame.

Rink coordinates: meters, origin at center ice, ``x`` along the length (-30.48..30.48),
``y`` across (-12.95..12.95). The main camera sits on the ``-y`` side looking toward ``+y``, so
``x < 0`` is the left of its view ("L"), ``x > 0`` the right ("R"), ``y < 0`` the near side and
``y > 0`` the far side.
"""
