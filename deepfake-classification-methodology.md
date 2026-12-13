# Building a real vs fake image classifier with classical machine learning

**Research question.** How accurately can a classifier distinguish real photographs from AI-generated images of people, animals, food, objects and scenes using only the pixels of a single image?

The aim is to build one reusable binary classifier. It should accept a complete image, compute a score and return **REAL (0)** or **FAKE (1)**. A photograph of a city street and an AI-generated rendering of a similar street should receive different labels even when neither contains a person.

| Label    | Definition for this study                                                                                                 | Example                              |
| -------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| REAL (0) | A camera photograph with documented photographic origin. Routine resizing or JPEG compression leaves the label unchanged. | A photograph of a dog in a park      |
| FAKE (1) | An image generated in full by an AI model, including GANs and diffusion models.                                           | A synthetic image of a dog in a park |

Exclude illustrations, ambiguous labels and partially edited photographs from the main experiment. A real photograph used with a misleading caption still belongs to the real class. This study evaluates image origin and cannot establish the truth of a claim about a picture.

## 1. Building the composite dataset

**Project decision.** We will build one composite dataset from all four sources below. The team will also generate fresh images for the final experiment and keep them separate from the composite.

**Proposed methodology.** Start with a small audit of each source, then sample equal numbers of REAL and FAKE images within each source. Include all four sources in training, validation and testing. This gives the classifier examples from every collection while reducing the risk that it learns to associate a particular dataset with one label. The sample sizes, split, features and evaluation procedure below are suggestions pending the audit.

### Check the four sources

| Source                                                                                                          | Contribution to the composite                                   | What to check before sampling                                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [ArtiFact](https://www.kaggle.com/datasets/awsaf49/artifact-dataset)                                            | Photographs and synthetic images across subjects and generators | Use the available source and generator metadata to exclude artwork, inpainting and other partial edits.                                                                                                                                     |
| [Super GenAI](https://www.kaggle.com/datasets/hiddenplant/sut-project)                                          | A second broad collection of real and generated scenes          | Check subject coverage in each class. Record the generator as unknown when the source does not identify it.                                                                                                                                 |
| [AI vs Real Images](https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset)                       | Examples of people, animals, food, cities and nature            | Count usable files by subject and class. Aim for 40 photographs and 40 generated images per subject if available.                                                                                                                           |
| [Deepfake Detection Dataset 2026](https://www.kaggle.com/datasets/chuneeb/deepfake-detection-dataset-2026/data) | Real and fully synthetic portraits                              | Check that the CSV links resolve. Check the reported coding of 1 for real and 0 for fake against the text labels before reversing it for this study. Confirm which fake images are fully generated. Exclude face swaps and ambiguous edits. |

For background on evaluating detectors across image sources, see the [ArtiFact paper by Rahman et al. (2023)](https://arxiv.org/abs/2302.11970).

### Suggested allocation

Use **8,000 images** as a planning target. Give the two broad collections equal weight, limit the portrait collection to 10% to leave room for other subjects, and start with a smaller quota for AI vs Real Images because its usable class counts need checking.

| Source                          |      REAL |      FAKE | Training (70%) | Validation (15%) | Test (15%) |     Total |
| ------------------------------- | --------: | --------: | -------------: | ---------------: | ---------: | --------: |
| ArtiFact                        |     1,700 |     1,700 |          2,380 |              510 |        510 |     3,400 |
| Super GenAI                     |     1,700 |     1,700 |          2,380 |              510 |        510 |     3,400 |
| AI vs Real Images               |       200 |       200 |            280 |               60 |         60 |       400 |
| Deepfake Detection Dataset 2026 |       400 |       400 |            560 |              120 |        120 |       800 |
| **Total**                       | **4,000** | **4,000** |      **5,600** |        **1,200** |  **1,200** | **8,000** |

The class columns and split columns describe the same images. For example, the proposed 120 test portraits from Deepfake Detection Dataset 2026 comprise 60 real and 60 generated images.

### How to build the sample

1. **Audit the sources.** Inspect a random pilot of 25 records per class from each source. Check whether the image opens, whether its origin supports the label and whether the intended use is permitted. Then count eligible images by source, class and subject across the candidate pool.
2. **Create one manifest.** Record the source, original identifier, original and standardised labels, subject, generator if known, dimensions, format, duplicate group and split. Keep a reason for each exclusion. Use the same subject categories across sources.
3. **Remove overlap before splitting.** Compare file hashes across all four sources, then review perceptual hash matches for resized or recompressed copies. Retain one copy per duplicate. Group related images by original photo, video or person when identifiers are available. Resolve conflicting labels or exclude the affected images.
4. **Sample within each source.** Match the subject distribution across classes where possible. If one class falls short, reduce both class quotas for that source equally and report the revised total. If a source has no eligible examples of one class, revisit its scope before finalising the four-source dataset.
5. **Split by group.** Use a fixed random seed and keep each group in one partition. Aim for the proportions above within each source and class. Prioritise keeping groups intact over exact quotas. Check for overlap again and save the manifest with the achieved counts.

The first decision after the audit is whether all four sources support the same definition of FAKE. For example, including face swaps would broaden the research question to cover partially manipulated photographs. Record that as a separate task if needed.

## 2. Candidate machine learning algorithms

Each candidate uses the same training groups and image features. The comparison determines which model to retain for prediction.

| Algorithm                            | How it classifies an image                                                                | What to test                                                                           |
| ------------------------------------ | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Logistic regression                  | Combines weighted features into a score and applies the sigmoid function.                 | Use as the baseline. Compare L2 regularisation strengths.                              |
| Gaussian discriminant analysis (GDA) | Estimates a mean for each class and a shared covariance matrix, then applies Bayes' rule. | Compare ordinary and regularised covariance estimates.                                 |
| Gaussian Naive Bayes                 | Models each feature separately within a class and assumes conditional independence.       | Investigate whether correlated texture features reduce performance.                    |
| k-nearest neighbours (kNN)           | Scores the image by the proportion of nearby training examples labelled fake.             | Compare 3, 5, 11 and 21 neighbours using standardised features and Euclidean distance. |

Logistic regression and shared-covariance GDA both learn linear decision boundaries. Comparing them shows how estimating class distributions affects performance. Gaussian Naive Bayes simplifies the dependence assumptions, while kNN uses local similarity.

## 3. Proposed methodology

### Training and evaluation

```mermaid
flowchart TD
    A["ArtiFact"] --> E["Verify labels and remove duplicates"]
    B["Super GenAI"] --> E
    C["AI vs Real Images"] --> E
    D["Deepfake Detection Dataset 2026"] --> E
    E --> F["Sample by source and class · 8,000 images"]
    F --> G["Training · 5,600"]
    F --> H["Validation · 1,200"]
    F --> I["Test · 1,200"]
    G --> J["Compare algorithms and features"]
    J --> K["Choose threshold and save classifier"]
    H --> K
    K --> L["Evaluate the composite test set"]
    I --> L
    I -->|Reuse 200 photographs| M["Evaluate matched pairs"]
    N["200 team-generated images"] --> M
    K --> M
```

1. **Prepare the full image.** Correct orientation, convert to RGB and resize the complete image to 200 × 200 pixels using the same interpolation for both classes. Retain the whole scene. Exclude filenames, metadata, folder paths and original dimensions from model inputs.
2. **Measure visual features.** Compute colour-channel means and standard deviations, greyscale entropy and sharpness. Add local binary pattern (LBP) histograms to represent texture and discrete cosine transform (DCT) band energies to describe fine and coarse detail.
3. **Train candidates.** Use five-fold grouped cross-validation on the training set. Fit standardisation and any learned feature selection on the training portion of each fold. Rank candidates by mean ROC-AUC across folds.
4. **Select the final model.** Refit the highest-ranked combination on all 5,600 training images. Choose the decision threshold that maximises balanced accuracy on the validation set. If thresholds tie, prefer the one with fewer false positives.
5. **Save and test.** Save the preprocessing settings, feature order, fitted scaler, model, class mapping and threshold together. Reload the classifier and verify that it reproduces the same predictions on a validation batch. Evaluate the composite test set once all choices are fixed. Apply the same saved classifier to the team’s images and matched controls without retuning.

### Predicting the label of a new image

```mermaid
flowchart TD
    A["One complete image"] --> B["Apply saved preprocessing and features"]
    B --> C["Compute fake score"]
    C --> D{"Score at or above threshold?"}
    D -->|Yes| E["FAKE · 1"]
    D -->|No| F["REAL · 0"]
```

For example, with an illustrative threshold of 0.60, a score of 0.72 returns FAKE and a score of 0.48 returns REAL. A score of 0.72 does not establish a 72% probability of forgery unless calibration has been verified.

## 4. Proposed experiments

### Experiment 1 — Which algorithm works best?

Compare the four algorithms on the same folds using all feature groups. Include a constant-class baseline. Report mean cross-validation ROC-AUC and its variation across folds. Use the same images for each candidate so differences are attributable to the modelling choices.

### Experiment 2 — Which image features help?

Evaluate each algorithm with five feature sets. Use basic statistics alone, LBP alone, DCT alone, LBP plus DCT, and all features together. This gives 20 combinations, including the four already evaluated in Experiment 1. Use the results to select a single model and feature set.

### Experiment 3 — Does combining four datasets help?

Compare three training samples of **2,000 images each** using the algorithm and features selected in Experiments 1 and 2. Take all samples from the training partition and balance the classes within each source.

| Training sample  | ArtiFact | Super GenAI | AI vs Real Images | Deepfake Detection Dataset 2026 |
| ---------------- | -------: | ----------: | ----------------: | ------------------------------: |
| ArtiFact alone   |    2,000 |           0 |                 0 |                               0 |
| Two sources      |    1,000 |       1,000 |                 0 |                               0 |
| All four sources |      850 |         850 |               100 |                             200 |

Compare ROC-AUC on the same validation images, overall and by source. Repeat with five fixed sampling seeds. The equal sample sizes let us examine how the source mix affects performance. Compare the four-source sample with the full 5,600-image training set separately to assess the effect of training size.

### Experiment 4 — How well does the classifier perform on the composite test set?

Evaluate the saved classifier on the 1,200 held-out images. Report overall results and results by source, subject and class. Compare portraits with other subjects to see whether strong portrait performance masks weaknesses elsewhere. Repeat on copies of both classes compressed at JPEG quality 80, keeping the threshold fixed.

All four sources also appear in training. This test measures performance on new images from familiar collections. To assess transfer to a new collection, an additional check could hold out one entire source at a time, repeat model selection and threshold tuning using only the other three, and report the four held-out scores separately.

### Experiment 5 — Can the classifier detect images we generate ourselves?

The team will create photorealistic images using a modern text-to-image diffusion model. We have yet to choose the generator. One candidate is [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512).

1. **Choose the comparison set before scoring.** From the composite test set, select 40 photographs and 40 existing generated images in each of five categories covering people, animals, food, cities and nature. Match source proportions across classes where possible. If a category has fewer eligible images, reduce both counts equally and report the actual sample size.
2. **Generate up to 200 images.** We will write one prompt per selected photograph describing the subject, setting and lighting. Use text alone and keep the first successful output for each prompt. Record the prompt, generator, version, settings and seed when available.
3. **Compare the two sets.** Score the existing generated images and the team’s images against the same real photographs using the saved classifier. Report missed detections overall and by category. Repeat the comparison after identical JPEG compression at quality 80.

At the proposed sample sizes, this adds **200 new images** to the 8,000-image study. The controls and comparison images already belong to the composite test set. No team-generated image enters training, validation or model selection.

## 5. Evaluation metrics

FAKE is the positive class. A false positive wrongly flags a photograph. A false negative accepts a generated image as real.

| Actual class |      Predicted REAL |      Predicted FAKE |
| ------------ | ------------------: | ------------------: |
| REAL         |  True negative (TN) | False positive (FP) |
| FAKE         | False negative (FN) |  True positive (TP) |

| Metric                | Definition                                             | Interpretation                                                           |
| --------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------ |
| **Balanced accuracy** | (Recall + Specificity) / 2                             | How well does the final decision rule recognise both classes?            |
| Accuracy              | (TP + TN) / (TP + TN + FP + FN)                        | What fraction of all predictions are correct?                            |
| Precision             | TP / (TP + FP)                                         | How often is a FAKE prediction correct?                                  |
| Recall                | TP / (TP + FN)                                         | What fraction of generated images are detected?                          |
| Specificity           | TN / (TN + FP)                                         | What fraction of real photographs are accepted?                          |
| False positive rate   | FP / (FP + TN)                                         | How often does the classifier flag genuine photographs?                  |
| F1-score              | 2TP / (2TP + FP + FN)                                  | How well does the classifier balance precision and recall for FAKE?      |
| ROC-AUC               | Area under the receiver operating characteristic curve | How well do scores separate real and generated images across thresholds? |

### Reporting the results

Use **balanced accuracy on the composite test set** in Experiment 4 as the proposed primary metric. Show the confusion matrix and ROC curve, then report each source’s balanced accuracy alongside the average of the four source scores. Giving each source equal weight in this second summary makes weaknesses on smaller collections easier to see.

For Experiment 5, subtract FAKE recall on the matched subset of existing generated images from FAKE recall on the team’s images. Report the difference in percentage points. A negative value means the classifier missed more of the team’s images. The same real photographs appear in both comparisons, so the false positive rate stays fixed.

Report counts and 95% confidence intervals. For the composite test, resample independent groups within sources. For the final experiment, keep each photograph and its corresponding team-generated image together when resampling and resample the existing generated images within the same subject categories.

All counts are planning targets. The sampling method and model settings remain open pending the source audit. No classifier performance has been measured.
