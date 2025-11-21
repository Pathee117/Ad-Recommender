#!/usr/bin/env bash

set -e

echo "Creating model directories..."
mkdir -p models/emotion
mkdir -p models/age_gender

echo "Downloading emotion model..."
curl -L \
  -o models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5 \
  "https://github.com/nmfadil/FER-Pretrained-MiniXception/raw/main/fer2013_mini_XCEPTION.102-0.66.hdf5"

echo "Downloading age/gender prototxt files..."
curl -L \
  -o models/age_gender/age_deploy.prototxt \
  "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt"

curl -L \
  -o models/age_gender/gender_deploy.prototxt \
  "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt"

echo "Downloading age/gender caffemodel files..."
curl -L \
  -o models/age_gender/age_net.caffemodel \
  "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel"

curl -L \
  -o models/age_gender/gender_net.caffemodel \
  "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel"

echo "All models downloaded."