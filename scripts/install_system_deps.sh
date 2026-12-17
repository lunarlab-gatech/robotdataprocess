#!/usr/bin/env bash
# Installs the non-Python system libraries robotdataprocess needs (Debian/Ubuntu only).
set -euo pipefail

# Use sudo only when not already root (e.g. inside a Docker container)
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

$SUDO apt-get update
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    `# open3d` \
    libegl1 \
    libgl1 \
    `# VideoGenerator H.264 re-encoding` \
    ffmpeg \
    `# matplotlib text.usetex (PathData.visualize_2D only_type1_fonts)` \
    cm-super \
    dvipng \
    ghostscript \
    texlive-fonts-recommended \
    texlive-latex-base \
    texlive-latex-extra

# cv_bridge for the ROS2 image publisher, only where ROS2 Humble is installed (its apt repository comes with it)
if [ -d /opt/ros/humble ]; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ros-humble-cv-bridge
fi
