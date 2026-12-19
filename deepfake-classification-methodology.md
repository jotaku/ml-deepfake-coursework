# Building a real vs fake image classifier with classical machine learning

**Research question.** Comparison of different classifier on distinguishing real photographs from AI-generated images of people, animals, food, objects and scenes using only the pixels of a single image.

The aim is to build one reusable binary classifier. It should accept a complete image, compute a score and return **REAL (0)** or **FAKE (1)**. A photograph of a city street and an AI-generated rendering of a similar street should receive different labels even when neither contains a person.

| Label    | Definition for this study                                                                                                 | Example                              |
| -------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| REAL (0) | A camera photograph with documented photographic origin. Routine resizing or JPEG compression leaves the label unchanged. | A photograph of a dog in a park      |
| FAKE (1) | An image generated in full by an AI model, including GANs and diffusion models.                                           | A synthetic image of a dog in a park |

Exclude illustrations, ambiguous labels and partially edited photographs from the main experiment. A real photograph used with a misleading caption still belongs to the real class. This study evaluates image origin and cannot establish the truth of a claim about a picture.

## Project scope

- **Core study.** Compare six classifiers across five handcrafted feature sets. Test whether a nonlinear support vector machine improves on a linear one and whether gradient boosting with XGBoost outperforms bagging with Random Forest.
- **Final image experiment.** Test the selected classifier on images the team generates with a modern diffusion model.
- **Interactive demo.** Let a user upload a photograph and inspect the saved classifier’s prediction.
- **Exploratory extension.** Test how well the image classifier transfers to video without retraining.

## 1. Building the composite dataset

**Project decision.** We will build one composite dataset from all four sources below. The team will also generate fresh images for Experiment 5 and keep them separate from the composite.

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

All six classifiers use the same training groups and feature sets. Each is eligible for the final model and the interactive demo. Section 3 describes how to select the winner.

| Algorithm                                                                     | How it classifies an image                                                                                                              | What to test                                                                                                                    |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Logistic regression                                                           | Combines weighted features into a score and applies the sigmoid function.                                                               | Use as the baseline. Compare L2 regularisation strengths.                                                                       |
| Gaussian discriminant analysis (GDA)                                          | Estimates a mean for each class and a shared covariance matrix, then applies Bayes' rule.                                               | Compare ordinary and regularised covariance estimates.                                                                          |
| k-nearest neighbours (kNN)                                                    | Scores the image by the proportion of nearby training examples labelled fake.                                                           | Compare 3, 5, 11 and 21 neighbours using standardised features and Euclidean distance.                                          |
| Support vector machine (SVM)                                                  | Finds a maximum-margin boundary between the classes. A kernel allows the boundary to curve in the original feature space.               | Compare linear and radial basis function (RBF) kernels. Tune the penalty parameter `C` for both and `gamma` for RBF.            |
| [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest) | Fits trees independently on bootstrap samples, considers a random subset of features at each split and averages the trees’ FAKE scores. | Tune the number of trees, the number of features considered per split and the minimum leaf size.                                |
| [XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)      | Builds trees sequentially. Each new tree updates the ensemble score to reduce the prediction loss.                                      | Tune tree depth, learning rate and number of boosting rounds. Check whether the validation gain justifies the extra complexity. |

### How to compare SVM kernels

Standardise the features using means and standard deviations estimated from each training fold. Apply that transformation unchanged to the corresponding held-out images. For the linear kernel, compare `C` values of 0.1, 1, 10 and 100. For RBF, try the same values of `C` with `gamma` values of 0.001, 0.01, 0.1 and 1. Treat these ranges as starting points. A polynomial kernel is an optional follow-up.

Select the kernel and its settings by grouped cross-validation inside each outer training fold. Keep the scores for the best linear and RBF settings separately so the effect of the kernel can be examined. The SVM entry in the main comparison uses the kernel chosen within that fold.

### What can the six classifiers tell us?

Logistic regression provides a linear benchmark. Regularised GDA tests whether estimating feature correlations helps, while kNN tests whether nearby images tend to share a label. The RBF SVM can capture nonlinear relationships between texture, colour and frequency features.

Random Forest and XGBoost let us compare two ways of combining trees. Random Forest averages predictions from independently trained trees. XGBoost adds trees sequentially to reduce the errors of the current ensemble. We will compare them on identical images and features, then check whether the better performer on the composite dataset also detects more of the team’s generated images.

Use the same evaluation procedure for all six. Check whether a model’s advantage is consistent across sources, especially when image compression differs between collections.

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
    I -->|Matched subset| M["Compare detection rates"]
    N["Up to 200 team-generated images"] --> M
    K --> M
    K --> O["Interactive photo demo"]
    K --> P["Exploratory video test"]
    Q["Independent videos"] --> P
```

1. **Prepare the full image.** Correct orientation, convert to RGB and resize the complete image to 200 × 200 pixels using the same interpolation for both classes. Retain the whole scene. Exclude filenames, metadata, folder paths and original dimensions from model inputs.
2. **Measure visual features.** Compute colour-channel means and standard deviations, greyscale entropy and sharpness. Add local binary pattern (LBP) histograms to represent texture and discrete cosine transform (DCT) band energies to describe fine and coarse detail.
3. **Train candidates.** Use the same five grouped folds of the training set for every candidate. Within each fold, tune hyperparameters using only its training groups. Fit any scaling and learned feature selection there too. If XGBoost uses early stopping, reserve groups inside that training portion to select the number of rounds. Score each model on the untouched outer fold.
4. **Select the final model.** Rank the 30 algorithm and feature combinations by mean outer-fold ROC-AUC. Tune the winning combination on the training set using grouped cross-validation, then refit it on all 5,600 training images. Choose the decision threshold that maximises balanced accuracy on the validation set. If thresholds tie, prefer the one with fewer false positives.
5. **Save and test.** Save the preprocessing settings, feature order, fitted transformations, model, class mapping, scoring method, software versions and threshold together. For an SVM, retain the fitted scaler, kernel and its settings. Reload the classifier and verify that it reproduces the same predictions on a validation batch. Evaluate the composite test set once all choices are fixed. Apply the same saved classifier to the team’s images and matched controls without retuning.

### Predicting the label of a new image

```mermaid
flowchart TD
    A["One complete image"] --> B["Apply saved preprocessing and features"]
    B --> C["Compute fake score"]
    C --> D{"Score at or above threshold?"}
    D -->|Yes| E["FAKE · 1"]
    D -->|No| F["REAL · 0"]
```

For an SVM, use the signed decision score with higher values indicating FAKE. The score can be negative or greater than one. Select the threshold on this same scale and use it unchanged for images, video frames and the demo. A score exactly equal to the threshold gives FAKE.

## 4. Proposed experiments

### Experiment 1 — Which algorithm works best?

Compare all six classifiers using all feature groups and the same five outer folds. Include a constant-score baseline for reference. For each classifier, report training ROC-AUC, mean held-out ROC-AUC and its variation across folds.

Use paired differences in held-out ROC-AUC to investigate two questions. Compute each difference on the same outer fold and show all five values.

- **Does a nonlinear boundary help?** Subtract the linear SVM score from the RBF SVM score after tuning each kernel independently within the training groups. Compare the linear SVM with logistic regression as a second reference.
- **Does boosting outperform bagging?** Give Random Forest and XGBoost the same number of tuning trials within each training fold. Subtract Random Forest’s held-out ROC-AUC from XGBoost’s on the same images. Positive differences favour XGBoost. Report the differences overall and by source wherever both labels are present.

### Experiment 2 — Which image features help?

Evaluate each classifier with basic statistics alone, LBP alone, DCT alone, LBP plus DCT, and all features together. This gives **6 algorithms × 5 feature sets = 30 combinations**. Reuse the six full-feature results from Experiment 1 and evaluate the remaining 24 combinations. Kernel choices and other hyperparameters are tuned within each combination. The constant-score baseline is excluded from the count.

Present mean outer-fold ROC-AUC in a table with six algorithm rows and five feature columns. For SVM, record which kernel each fold selected. Use the same selection rule for all six algorithms.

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

**Secondary comparison of the two ensembles.** Before scoring any test images, fit Random Forest and XGBoost with the full feature set from Experiment 1. Fix each model’s threshold on the validation set using the rule in Section 3. Report FAKE recall on both sets of generated images and the false positive rate on the shared photographs. Compare each model’s change in recall. Keep the primary classifier selected in Section 3 unchanged. Describe the generator as unseen only if the training records confirm its absence.

At the proposed sample sizes, this adds **200 new images** to the 8,000-image study. The controls and comparison images already belong to the composite test set. No team-generated image enters training, validation or model selection.

### Experiment 6 — Can a still-image classifier recognise AI-generated video?

This exploratory experiment asks whether the saved classifier transfers to video without training on video frames. It uses only visual information from individual frames, so it cannot directly detect inconsistencies in motion or sound.

1. **Select independent videos.** Aim for 50 camera-recorded and 50 fully AI-generated clips with documented origins. Match subjects, duration, resolution and compression across classes where possible. Exclude face swaps, partially edited clips and material related to the image dataset. Record the source, generator when known and any shared original clip.
2. **Sample frames.** Use OpenCV to divide each clip into equal time intervals and extract the middle frame of each interval. Compare 1, 5, 10, 20 and 50 frames on the same clips. Verify that every clip has at least 50 distinct frame positions before the comparison.
3. **Apply the saved classifier.** Use the image preprocessing, features and threshold from Experiment 4. Set the primary rule before evaluation to the **mean FAKE score of 10 frames**. Classify the video as FAKE when that mean reaches the saved threshold.
4. **Compare aggregation rules.** For each frame count, compare the primary approach with the alternatives below. Treat these comparisons as exploratory. Keep the primary rule fixed when reporting the final result.

| Rule          | When the video is labelled FAKE                                                    |
| ------------- | ---------------------------------------------------------------------------------- |
| Mean score    | The average frame score reaches the image threshold.                               |
| Median score  | The median frame score reaches the image threshold.                                |
| Maximum score | At least one frame reaches the image threshold.                                    |
| Majority vote | More than half the frames are labelled FAKE. For a tie, apply the mean-score rule. |

Report video-level balanced accuracy, FAKE recall and false positive rate. Plot performance against frame count and include processing time per clip. Check whether the maximum rule flags more genuine videos as the number of frames grows. Report frame-level errors separately to illustrate the effect of blur and compression.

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

Report counts and 95% confidence intervals. For the composite test, resample independent groups within sources. For Experiment 5, keep each photograph and its corresponding team-generated image together when resampling and resample the existing generated images within the same subject categories.

For Experiment 6, count each video once. Estimate uncertainty by resampling whole videos, grouping clips from the same original together. Use the same resampled groups for all aggregation rules. At the proposed sample size, one additional missed fake video reduces recall by two percentage points.

## 6. Interactive classifier demo

Build a local **Streamlit** application around the saved classifier. The first version should accept one JPEG or PNG at a time. A user should be able to inspect a prediction and understand how the threshold affected it.

| Step    | What the user sees                                  | What the application does                                                                                                                                                                                                                                                               |
| ------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Upload  | A file picker and preview                           | Use [Streamlit’s file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) and Pillow to check the file type, size and image dimensions. Reject unreadable files with a clear message.                                                                   |
| Analyse | An **Analyse image** button                         | Run the same preprocessing, feature extraction and fitted transformations used in Experiment 4. Use the saved scoring method and class mapping. For an SVM, display the signed decision score alongside its threshold.                                                                  |
| Inspect | The predicted label, FAKE score and fixed threshold | Show how the score compares with the threshold. Explain that a prediction can be wrong and cannot establish an image’s authenticity.                                                                                                                                                    |
| Explore | An optional explanation panel                       | Show feature values. If Random Forest or XGBoost is selected, use [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) to display which features pushed the model output towards REAL or FAKE. Label the output scale and avoid causal claims. |

**Illustrative SVM result.** A decision score of 1.20 exceeds an example threshold of 0.35, so the app displays **FAKE**. Avoid displaying the score as a percentage. A probability estimate would require separate calibration and validation.

### Implementation and checks

- Keep preprocessing and prediction in one Python function shared by the experiment scripts and the app. Load the selected model once and run inference without retraining.
- Process uploads in memory, clear the previous result when the image changes and avoid saving user photographs or adding them to the dataset.
- Before the demonstration, compare scores and labels from the app with those from the evaluation script on the same validation images. Test a corrupt file, an oversized image and a score exactly at the threshold.
- If the video extension is completed, add a separate video tab. Show the sampled frames, a score timeline and the fixed 10-frame mean decision. Label video results as exploratory.

All sample sizes and model settings are proposals pending the source audit. The demo and video evaluation are planned work. No classifier performance has been measured.
