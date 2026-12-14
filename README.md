# UNO Game-State Recognition with Classical Computer Vision

Group project · EPFL Image Analysis and Pattern Recognition (IAPR) 2026 · Kaggle challenge
Team of 3 students.

From a single photo of an UNO game, the system recovers the **center card**, the **hand of each of the four players** and the **active player**. It uses classical computer vision only, without deep learning, under a limit of 14 million model parameters. The tables include a very textured background whose colors overlap with the cards.

Scoring: card recognition counts for 80 % (F1 score over all hands), the active player for 10 % and the center card for 10 %.

## My contribution: segmentation, card detection and player assignment

### 1. Background-adaptive HSV segmentation
UNO cards use a small set of known colors, so the first step is HSV masking. The red tones of the tropical table, however, overlap with the red cards.
- **Automatic background classification:** random pixels are sampled near the image borders, where cards are rarely found. If most of them are white (low saturation, high value), the background is clean. Otherwise, it is noisy.
- **Two sets of HSV thresholds**, one for clean backgrounds and a stricter one for noisy backgrounds.
- **Morphological closing and then opening** fill gaps inside the cards and remove small isolated noise.

![HSV mask on the noisy table](docs/hsv_mask.png)

### 2. Geometric card detection
Since the mask can't remove all of the background, the remaining noise is filtered with geometric rules:
1. Contour extraction, then a filter on arc length.
2. Polygon approximation. A contour is kept only if it contains at least one long segment.
3. **Detection of right angles** between pairs of segments, to recognize the rectangular corners of the cards.
4. Reconstruction of each rectangle from the known card dimensions.
5. **Removal of duplicates:** a card's two colored regions can produce two rectangles. When two rectangles have close centers and similar orientations, only one is kept.
6. **Perspective-rectified crop** of each card, stored with its center position.

![Long segments, right angles and detected cards](docs/card_detection.png)

### 3. Assignment of cards to players
- The **center card** is the detected card closest to the center of the image.
- The table is split into **four triangular zones**, each going from the center card to two corners of the image.
- Each card is assigned to the zone where the vector from the center card has a positive projection on both bounding corner vectors.

![Partition of the table between the players](docs/player_partition.png)

## Rest of the pipeline (teammates)

- **Classification:** two corner regions of interest per card, color found with HSV masking, and symbol recognized with **HOG + linear SVM**. The model was trained on 2,484 samples (23 augmentations per region) and uses about 87k parameters.
- **Active player detection:** the dealer token is detected as the remaining foreground blob after excluding the cards.
- **Kaggle submission formatting.**

## Results

- **Kaggle score:** 0.845 (weighted: card F1 80 %, active player 10 %, center card 10 %)
- **Ranking:** 19th out of 69 teams (top 30 %)

## Known limitations

- Some table patterns still form right angles and become false card candidates. The classification step rejects most of them.
- Heavily overlapping cards can produce extra rectangles.

## Tech stack

Python · OpenCV · NumPy · scikit-learn · scikit-image
