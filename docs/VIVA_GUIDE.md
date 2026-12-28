# Viva guide

Everything you need to present and defend this project. Every number here comes from `reports/metrics/` and
`experiments/`; if you rerun anything, rerun `python create_ppt.py` and check this guide against `reports/RESULTS.md`.
The theory behind each answer is in `docs/TECHNICAL_DEEP_DIVE.md` (Chapters 15–20) and `docs/MODEL_ARCHITECTURE.md`.

## 1. Before the viva (checklist)

| Step | Command or action | Why |
|---|---|---|
| Open a terminal in the project folder | `cd deepfake-detector`, then activate the venv (`.venv\Scripts\activate`) | Everything runs from here |
| On a new machine: get the models | README, Setup: install, then `gh release download demo-assets ...` | Do this the day before; after that the app needs no internet |
| Start the app | `streamlit run app/streamlit_app.py` | It opens at http://localhost:8501; the first page load takes ~20 s while the models load |
| Open the slides | `Deepfake_Detection_Presentation.pptx` | Speaker notes under each slide say what to say |
| Open the notebook | `notebooks/deepfake_analysis.ipynb` (already run, outputs saved) | Shows the work end to end; can be re-run live (*Restart & Run All*, a few minutes) |
| Close other GPU programs | | The app and notebook use the GPU |
| Have `reports/RESULTS.md` open in a tab | | Every number, with what it means |

## 2. The 2-minute pitch

> "Image generators can now make faces of people who don't exist. I asked two questions: can a model reliably
> tell real faces from generated ones, and is it better to train a specialist network for that or to reuse a large
> foundation model and train only one small layer on top?
>
> I used the public 140k Real and Fake Faces dataset: 70,000 real Flickr faces and 70,000 StyleGAN faces. I
> compared EfficientNet-B0, fully fine-tuned, with a frozen CLIP model plus a linear probe. On clean test images
> the specialist is almost perfect, 99.94% against 94.58%, while CLIP trains about 4,500 times fewer weights in a
> fraction of the time.
>
> But clean accuracy hid a problem: a 1-pixel blur or halving the resolution drops EfficientNet to coin-flip level.
> A Fourier analysis explains why: generated faces carry less fine detail than real photos, and blur erases
> exactly that difference. So I retrained EfficientNet on damaged images, which keeps 99.91% on clean images
> and never drops below 94.8% at any damage level, where the original fell to 50% and CLIP to 70%, at no extra
> serving cost. The open problem is fakes from generators these models have never seen."

## 3. Demo script (about 4 minutes)

| Step | Where | Do | Say |
|---|---|---|---|
| 1 | Detect tab | Keep "Test-set sample", pick **Fake face #1** | "Three models, same image. Each card shows the verdict and the probability that the face is fake." |
| 2 | Detect tab | Point at the Grad-CAM row | "Red areas pushed the network towards its answer. Only for the two CNNs: CLIP is a transformer." |
| 3 | Robustness lab | Choose **Blur**, move the level to **1.0**, then **2.0** | "This is the blur from the robustness test. Watch the original EfficientNet: it starts calling the fake 'real'. The robust one holds." |
| 4 | Robustness lab | Choose **Downscale 0.5** | "Half resolution: the same collapse. Both remove fine detail, which the frequency analysis shows is the clue." |
| 5 | Compare tab | Scroll the table | "The same numbers as the slides, read from the result files." |
| 6 (optional) | Detect tab | Upload a phone photo of a face | "Real photos are cropped to the face first, framed like the dataset, because the models only saw cropped faces." |

If the demo fails: the slides contain a screenshot (slide 15), and the notebook shows the same blur experiment on
one face (section 7).

## 4. If time is short

| Time | Slides to show |
|---|---|
| 5 minutes | 1, 2, 8, 10, 11, 12, 17 |
| 10 minutes | 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 17 |
| 15 minutes + demo | all 18, demo after slide 15 |

## 5. Glossary in plain words

| Term | Plain meaning |
|---|---|
| Transfer learning | Start from a network already trained on a big dataset (ImageNet) instead of from random weights |
| Fine-tuning | Keep training that pretrained network on your own task, usually with a small learning rate |
| Backbone / head | Backbone: the feature-extracting layers. Head: the last layers that turn features into the answer |
| Freezing | Not updating some weights during training |
| Linear probe | Freeze a big model and train only one linear layer on its features; tests how useful the features are |
| Foundation model | A large model trained on huge, broad data (CLIP: 400M image–caption pairs), reused for many tasks |
| CLIP | OpenAI model that learned to match images with their captions; its image encoder gives general visual features |
| Vision Transformer (ViT) | Splits the image into patches (32 × 32 pixels for ViT-B/32) and relates them with attention instead of convolutions |
| EfficientNet-B0 | A small, efficient convolutional network (Tan & Le, 2019) |
| Augmentation | Showing slightly changed copies of training images (crop, flip, colour) so the model learns the content, not one exact picture |
| Label smoothing | Train towards 0.95/0.05 instead of 1/0 targets, so the model does not become over-confident |
| Early stopping | Stop training when validation loss stops improving |
| Cosine schedule | Lower the learning rate smoothly along a cosine curve during training |
| Validation set | Images used during training to pick the best epoch; never used to update weights |
| Test set | Images used once at the end; never seen in training or model selection |
| Accuracy | Share of all images classified correctly |
| Precision (fake) | Of the faces called fake, how many really are fake |
| Recall (fake) | Of the real fakes, how many were caught |
| F1 score | One number combining precision and recall (their harmonic mean) |
| ROC curve / ROC-AUC | The trade-off between catching fakes and wrongly flagging real faces over every possible threshold; AUC 1.0 = every fake scores above every real face |
| Confusion matrix | Table of true class against predicted class; off-diagonal cells are mistakes |
| Threshold | The fake probability above which we say "fake" (here 50%) |
| Grad-CAM | Heatmap of the image regions that pushed a CNN towards its answer, from the gradients at the last convolutional block |
| Fourier transform / spectrum | Splits an image into patterns from coarse (shape, lighting) to fine (pixel texture); the spectrum shows how much of each is present |
| Robustness | How well accuracy holds when images are damaged (compressed, blurred, noisy, shrunk) |
| Latency / throughput | Time per image / images per second |
| Zero-shot | Classify by comparing an image with a text description of each class; nothing is trained |
| k-NN probe | Store the features of labelled images; a new image takes the majority label of its k most similar stored images |
| LoRA | Train two thin matrices whose product is added to a big frozen weight matrix; few trained weights, no extra serving cost |
| Adapter / prompt tuning | Other ways to add a few trainable weights (small layers, or learned extra tokens) to a frozen model |
| LP-FT | Linear probe first, then full fine-tuning; protects pre-trained features from a random new head |
| Feature distortion | Damage to pre-trained features from fine-tuning with a random head; hurts on unfamiliar data |
| Contrastive learning | Learning by pulling matching pairs (image and its caption) together and pushing mismatched pairs apart |
| Patch / token | A 32 × 32-pixel piece of the image, turned into a vector of 768 numbers that the transformer works on |
| Self-attention | Each token builds a weighted mix of all tokens, with weights from how well its query matches their keys |
| Domain shift | The images at use time differ from the training images (for example, a phone photo against a cropped dataset face) |
| Shortcut learning | A model learns the easiest clue that works on its training data, even if that clue is fragile |

## 6. Likely questions and short answers

### About this project and your work

**What is new compared with your Deep Learning course project?**
The earlier project trained EfficientNet-B0 on a MacBook (98.1% test accuracy). For this course I retrained it on a
GPU with a fixed training/test scale mismatch (99.94%), added CLIP as a second model family, ran a robustness study,
explained the result with a frequency analysis, trained a robust third model, measured training and serving cost,
and rebuilt the notebook, app and slides around the new results.

**Did you use any tools to help you?**
Answer honestly, in your own words. If you used an AI coding assistant, say so, and say what you decided and checked
yourself (for example: which experiments to run, reading the results, checking numbers against the saved files).
Examiners value honesty and your own understanding more than who typed each line.

**How do you know the numbers are right?**
Every number comes from files the scripts write (`reports/metrics/`). Every test prediction is saved per image, the
notebook re-runs each saved model live on 2,000 test images and matches the saved results, the code has unit tests
(`pytest`), and the seed is fixed (42).

### Data

**Why this dataset?**
It is public, balanced (70k/70k), large, and already aligned and cropped, so the comparison isolates the models.

**Could test images leak into training?**
No: the split is fixed and the test images are never used for training or picking the epoch. But test images come
from the same sources (FFHQ, StyleGAN) as training images, so the test measures "same generator" performance, not
generalisation to new generators.

**Why is "fake" the positive class?**
The task is catching fakes, so recall = "share of fakes caught" and precision = "how often a fake alarm is right".
(The earlier Mac run reported these for the "real" class by mistake; this is fixed.)

### Models and training

**Why EfficientNet-B0?**
It is small (4.66M weights), accurate for its size and fast; it fits a 6 GB GPU with batch 32. Its weights:
a 4.0M ImageNet backbone plus a new head of 656,898 weights (1280 → 512 → 2).

**Why CLIP, and why only a linear probe?**
CLIP's features come from 400M image–caption pairs, so they are very general. Ojha et al. (CVPR 2023) showed a
linear probe on CLIP features generalises across generators better than a fully trained detector. A linear probe
also trains only 1,026 weights (512 × 2 + 2) and cannot overfit much.

**Why two training phases for EfficientNet?**
The new head starts random; training it first (backbone frozen) avoids large, random gradients damaging the
pretrained backbone. Then everything is fine-tuned with a 10× smaller learning rate.

**Why is validation accuracy higher than training accuracy?**
Training images are augmented (cropped, rotated, partly erased; for the robust model also damaged) and dropout is on,
so training is the harder task.

**Why does the validation loss stay around 0.20?**
With label smoothing 0.1 the lowest possible loss is about 0.199, so the model is at its floor, not stuck.

**Why did accuracy jump from 98.1% (Mac run) to 99.9%?**
The old training crop (`Resize(256) + RandomCrop(224)`) showed faces at a larger scale than at test time
(`Resize(224)`). `RandomResizedCrop(224, scale 0.85–1.0)` matches the scales. This was not tested in isolation, so I
call it the most likely cause.

**Is 99.94% overfitting?**
No: it is measured on 20,000 unseen test images, and validation and test agree. It is, however, a same-source
result; it does not mean 99.94% on images from the internet.

### Metrics

**Under blur, EfficientNet's accuracy is 50% but its ROC-AUC is still high. How?**
ROC-AUC asks whether fakes still score higher than real faces; accuracy also needs the scores to be on the right side
of 50%. Under blur, almost all scores fall below 50% (everything called "real"), but fakes still tend to score higher.
Part of the loss is the threshold, not lost information.

**Which matters more here, precision or recall?**
It depends on use: a platform screening uploads wants high recall (catch fakes); accusing a real person of being
fake is costly, so precision matters too. F1 balances both; the threshold can be moved to trade one for the other.

### CLIP and the training types

**What are the ways to adapt a pre-trained model like CLIP?**
A ladder from "train nothing" to "train everything": zero-shot (compare the image with text prompts, nothing
trained), k-NN probe (store labelled examples, vote by similarity), linear probe (train one layer on frozen
features), parameter-efficient fine-tuning (LoRA, adapters, prompt tuning: a few new weights inside a frozen model),
partial fine-tuning (last blocks), full fine-tuning (every weight). I used a linear probe for CLIP and full
fine-tuning for EfficientNet, the two ends of the ladder. (Deep Dive, Chapter 16.)

**How was CLIP pre-trained?**
Contrastive learning on 400 million image–caption pairs: in each batch, every image must pick its own caption out
of all captions in the batch (and every caption its image). The loss pulls matching pairs together and pushes the
rest apart in a shared 512-number space.

**How does a Vision Transformer see an image?**
ViT-B/32 cuts the 224 × 224 image into 49 patches of 32 × 32 pixels, turns each into a 768-number token, adds a
class token and position information (50 tokens), and runs 12 layers of self-attention, where every token weighs
every other token. The class token's output becomes the image embedding.

**Why not zero-shot?**
Zero-shot only works for ideas that internet captions describe. Captions rarely say whether a face is generated, and
the clue is in pixel-level detail, not in the content. I did not run it; it would be a cheap extension.

**Why not fine-tune CLIP fully?**
The question was whether CLIP's general features, unchanged, already separate real from fake; fine-tuning would
answer a different question. It would also cost about 3 hours for 10 epochs on my GPU (an estimate) and risks
"feature distortion" (Kumar et al., ICLR 2022): a random new head sends noisy gradients that damage the pre-trained
features. The next step would be LP-FT or LoRA on CLIP.

**What is LoRA?**
Low-Rank Adaptation: instead of changing a big weight matrix W, train two thin matrices B and A and use W + B·A.
For ViT-B/32 with rank 8 on the attention's query and value matrices that is about 295,000 trained weights, 0.3% of
the model. After training, B·A is added into W, so serving costs nothing extra.

**What does the linear probe's 94.6% tell you?**
A linear layer can only draw a flat boundary, so 94.6% means most real and fake faces are already separated in
CLIP's feature space, and the rest are not separable by any flat cut there. Full training reaches 99.9% because it
can learn the fine pixel clues CLIP was never trained to notice.

**Why extract the CLIP features only once?**
The encoder is frozen, so every image gives the same features every epoch. Extracting them once took 7.1 minutes;
the 300 probe epochs then took under half a minute. That is also why there is no augmentation for the probe: a
random crop would change the features and force the encoder to run again every epoch.

**Why learning rate 1e-2 for the probe, ten times the usual?**
The features are scaled to length 1, so the layer needs large weights to give confident answers. A first run at
1e-3 for 30 epochs had not converged; 1e-2 with cosine decay over 300 epochs did (best epoch 150).

**Is your EfficientNet's two-phase training a known method?**
Yes: it is LP-FT, "linear probe, then fine-tune" (Kumar et al., 2022). Train the new head on a frozen backbone
first, then fine-tune everything with a small learning rate, so the random head cannot damage the backbone. My CLIP
model stops after the first half of that recipe.

**What is QuickGELU and why does it matter?**
The activation function OpenAI trained CLIP with: x · sigmoid(1.702x), a fast version of GELU. Loading OpenAI's
weights into a model with plain GELU gives slightly wrong features, so I load the `ViT-B-32-quickgelu` setting.

### Robustness and the frequency analysis

**Why does blur break EfficientNet but JPEG much less?**
The Fourier analysis shows the largest real-vs-fake gap in the fine-detail bands (band 5 of 6). Blur and downscaling remove fine
detail; moderate JPEG keeps more of it. EfficientNet learned to rely on that fine detail.

**Why is CLIP more robust than the original EfficientNet?**
Its frozen features describe images at a coarser, more semantic level, so small pixel changes matter less (worst
case 70.0% against 50.0%). But it is less sensitive to the fine clues too, which is why its clean accuracy is lower.
The robust EfficientNet beats CLIP at every damage level.

**What exactly does the frequency figure show?**
The average log-magnitude Fourier spectrum of 2,000 real and 2,000 fake test faces, split into 6 bands from coarse to
fine. Fakes are lower in every band; after a 1 px blur the coarse-band gap is unchanged but most of the finest-band
gap is gone (finest band: -0.057 → -0.011, 81% of the gap removed). This matches Durall et al. (CVPR 2020): GANs fail to reproduce the high-frequency
spectrum of real images.

**How were the damage levels chosen?**
To cover everyday cases: JPEG quality 90 to 30 (messaging apps), blur 0.5 to 2 px (focus, smoothing), noise
(low light), downscaling to 75%–25% (thumbnails). Each level is applied to all 20,000 test images.

### The fix

**What changed in the robust model?**
Only the training data: half of the training images get one random damage (JPEG 30–95, blur 0.3–2 px, noise
0.01–0.1, downscale 0.25–0.9) before the usual augmentation (Wang et al., CVPR 2020). Same network, same recipe.

**Did it cost clean accuracy?**
Very little: 99.910% against 99.935%, 18 mistakes instead of 13 in 20,000. It catches more fakes (5 missed instead
of 10) but flags more real faces (13 instead of 3). In return, the worst case under damage rose from 50.0% to 94.84%.

**Is it really robust, or did it just see the test damage?**
It saw the same kinds of damage (at random levels), so the result shows the weakness is fixable, not robustness to
damage it has never seen. A stronger test would hold one kind out of training; that is listed as future work.

**Did you find any bugs in your own pipeline?**
Yes. A final code review found that the 4 data-loading workers each copied the damage transform's random generator in
the same state, so they all drew the same damage sequence: the robust model saw about a quarter as many distinct
damages as designed. I fixed it with a test (each worker now uses its own seed). The reported model was trained before
the fix and still reaches a 94.8% worst case; retraining would only add variety. Say this openly: finding and
testing your own bugs is part of the work.

### Explainability

**How does Grad-CAM work?**
It takes the gradient of the "fake" (or "real") score with respect to the last convolutional feature maps,
averages it per map to get an importance weight, and sums the weighted maps into a 7 × 7 heatmap, upsampled to the
image. Red = pushed the answer most.

**Why no Grad-CAM for CLIP?**
CLIP's encoder is a vision transformer without convolutional feature maps; it would need attention-based methods
(for example attention rollout).

**Does Grad-CAM prove the model is right?**
No. It is a coarse sanity check that the model looks at the face and its texture, not at a border or watermark.

### Cost and deployment

**Which model would you deploy?**
For StyleGAN faces in good-quality images: the robust EfficientNet: 99.91% on clean images, at least 94.8% under every
tested damage, 6.6 ms per image on the GPU and 13 ms on the CPU, and small (18.8 MB of weights). If new, unknown generators matter most, I would test CLIP-based probes further,
because of their reported generalisation.

**CLIP trains far fewer weights. Why is it bigger and slower to serve?**
Training only touches the linear layer, but answering still runs the whole frozen encoder (87.8M weights) on every
image: about 4.4 billion multiply-adds against EfficientNet's 0.39 billion. On the GPU it handles 322 images/s
against 1,047 (batch 128); on the CPU it takes 29.8 ms against 13.7 ms. One image at a time on the GPU, all three
take about 6.7 ms, because the GPU is mostly waiting on overhead then.

**Does CLIP need more GPU memory?**
No, less: 834 MB against 1,441 MB at batch 128. A ViT holds only 50 tokens per layer, while EfficientNet's early
layers hold large 112 × 112 feature maps. Its weights file is larger (351 MB) because it stores the whole encoder.

**How is energy computed?**
Training time × the GPU's 125 W power limit. Real power draw is lower, so it is an upper bound, not a measurement.

### Limits and next steps

**Would this detect Stable Diffusion or Midjourney images?**
Not reliably: it was trained and tested on one generator. Detectors trained on one generator often fail on others.
Testing on other generators is the first next step.

**What would you do with more time?**
Test other generators without retraining, try a larger CLIP (ViT-L/14), hold one damage type out of training,
repeat runs with several seeds for error bars, and calibrate the threshold on the validation set.
