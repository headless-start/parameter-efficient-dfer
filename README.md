# Parameter-Efficient Facial Expression Recognition for Driver Monitoring

A camera in a car can watch for anger, fear or sadness in the driver's face, but
labelled images of drivers are scarce. This project takes a Vision Transformer
that already recognises expressions in ordinary photos and runs a controlled
comparison of four ways of adapting it to drivers, from retraining all of it to
retraining almost nothing.

LoRA trained 0.18 % of the weights and reached 99.00 % mean accuracy, against
97.55 % when all 85.8 million weights were retrained.

<img src="assets/overview.png" width="100%" alt="Accuracy and number of trained weights for the four strategies">

This is the code of my MSc thesis at BTU Cottbus-Senftenberg (2026),
*Parameter-Efficient Adaptation of Facial Expression Recognition Models for
Driver Monitoring*, advised by Dr.-Ing. Ibtissam Saadi and
Prof. Dr. habil. Douglas W. Cunningham. The trained models are on
[Hugging Face](https://huggingface.co/headless-start/parameter-efficient-dfer).

## Main findings

<table>
  <tr>
    <th width="300" align="left">Question</th>
    <th width="700" align="left">Answer</th>
  </tr>
  <tr>
    <td align="left"><b>Must the whole network be retrained?</b></td>
    <td align="left">No. LoRA reached 99.00&nbsp;% and AdaptFormer 98.45&nbsp;%, both above the 97.55&nbsp;% of full fine-tuning.</td>
  </tr>
  <tr>
    <td align="left"><b>How much does that save?</b></td>
    <td align="left">LoRA trained 564 times fewer weights and AdaptFormer 72 times fewer. LoRA used a third less training memory and stores 0.6&nbsp;MB per adapted model instead of 343&nbsp;MB.</td>
  </tr>
  <tr>
    <td align="left"><b>Which strategy has the best balance?</b></td>
    <td align="left">LoRA at rank 4. It was the most accurate, and its update can be merged into the network, so the deployed model is no larger.</td>
  </tr>
  <tr>
    <td align="left"><b>What mattered most in tuning?</b></td>
    <td align="left">The learning rate, more than the size of the added parts. LoRA's smallest rank scored best.</td>
  </tr>
  <tr>
    <td align="left"><b>Is training only the classifier enough?</b></td>
    <td align="left">No. The linear probe reached 93.27&nbsp;%, so adapting the inside of the network helped.</td>
  </tr>
  <tr>
    <td align="left"><b>What do the models confuse?</b></td>
    <td align="left">Mostly disgust with anger. LoRA, AdaptFormer and full fine-tuning share this mistake.</td>
  </tr>
  <tr>
    <td align="left"><b>What is still open?</b></td>
    <td align="left">How well this works for new drivers, and how light or a covered face affects it.</td>
  </tr>
</table>

## How it works

<img src="assets/example.png" width="100%" alt="Face detection, cropping, augmentation and attention map on one photo">

*An illustration on a public-domain photo (National Cancer Institute, 1988),
which is in neither dataset. Red marks the regions that drove the prediction.*

1. **Start** from a ViT-B/16 pre-trained on ImageNet.
2. **Learn expressions** on [FER+](https://github.com/microsoft/FERPlus), about
   21,700 web photos of faces showing six emotions. The model reaches 93.21 % on
   the FER+ test images.
3. **Adapt to drivers** on [KMU-FED](https://cvpr.kmu.ac.kr/KMU-FED.htm), 1,106
   near-infrared images of 12 drivers, in four different ways:

<img src="assets/strategies.png" width="100%" alt="Which parts of the network each strategy trains">

## Results

This is a controlled comparison: the four strategies share one starting model,
one ten-fold split and one training procedure. Only the strategy and its searched
settings differ.

<table>
  <tr>
    <th width="180" align="left">Strategy</th>
    <th width="150" align="right">Accuracy (%)</th>
    <th width="150" align="right">Weights trained</th>
    <th width="140" align="right">Stored per model</th>
    <th width="130" align="right">Peak memory</th>
    <th width="130" align="right">Time per epoch</th>
    <th width="120" align="center">Download</th>
  </tr>
  <tr>
    <td align="left">Full fine-tuning</td>
    <td align="right">97.55 ± 4.11</td>
    <td align="right">85,803,270</td>
    <td align="right">343 MB</td>
    <td align="right">3.21 GiB</td>
    <td align="right">9.1 s</td>
    <td align="center"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/full_ft">10 models</a></td>
  </tr>
  <tr>
    <td align="left">Linear probe</td>
    <td align="right">93.27 ± 6.83</td>
    <td align="right">4,614</td>
    <td align="right">0.02 MB</td>
    <td align="right">0.57 GiB&nbsp;*</td>
    <td align="right">3.7 s</td>
    <td align="center"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/linear_probe">10 models</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">98.45 ± 2.43</td>
    <td align="right">1,194,246</td>
    <td align="right">4.8 MB</td>
    <td align="right">1.92 GiB&nbsp;*</td>
    <td align="right">6.7 s</td>
    <td align="center"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/adaptformer">10 models</a></td>
  </tr>
  <tr>
    <td align="left"><b>LoRA</b></td>
    <td align="right"><b>99.00 ± 2.59</b></td>
    <td align="right"><b>152,070</b></td>
    <td align="right"><b>0.6 MB</b></td>
    <td align="right"><b>2.11 GiB</b></td>
    <td align="right"><b>7.2 s</b></td>
    <td align="center"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/lora">10 models</a></td>
  </tr>
</table>

*Accuracy: mean and standard deviation over ten folds. The last three strategies share one
343 MB base model. \* Measured in the first run of the search only.*

**All 181 trained models** are on [Hugging Face](https://huggingface.co/headless-start/parameter-efficient-dfer).
The [full list](#all-settings-models-and-plots) links every file.

### Where the models go wrong

Most errors of LoRA, AdaptFormer and full fine-tuning are disgust or sadness read
as anger. The linear probe's most common mistake is reading fear as happiness.
Errors are in red.

<img src="assets/confusion.png" width="100%" alt="Confusion matrices of the four strategies">

### What it costs

The gap in storage grows with every model you keep: fifty fully fine-tuned models
take 17 GB, fifty LoRA models 0.37 GB.

<img src="assets/costs.png" width="100%" alt="Storage, training memory and training time of the four strategies">

### How training goes

Full fine-tuning's loss on held-out images rises again after the first epochs, a
sign of overfitting, while that of LoRA and AdaptFormer stays low.

<img src="assets/curves.png" width="100%" alt="Accuracy and loss on held-out images during training">

### Beside published results

Accuracy on KMU-FED as reported with ten-fold cross-validation. The published
models differ from this work and from each other in folds, preprocessing and
training, so read each number in its own setting.

<table>
  <tr>
    <th width="330" align="left">Model</th>
    <th width="470" align="left">Type</th>
    <th width="200" align="right">Accuracy (%)</th>
  </tr>
  <tr>
    <td align="left"><a href="https://doi.org/10.1109/SIPROCESS.2019.8868735">Connected CNN</a> (2019)</td>
    <td align="left">Convolutional network</td>
    <td align="right">97.3</td>
  </tr>
  <tr>
    <td align="left"><a href="https://doi.org/10.1109/CVMI59935.2023.10464794">DFER-GCViT</a> (2023)</td>
    <td align="left">Global Context ViT, fully fine-tuned</td>
    <td align="right">98.27</td>
  </tr>
  <tr>
    <td align="left"><a href="https://arxiv.org/abs/2409.03438">ShuffViT-DFER</a> (2024)</td>
    <td align="left">Two lightweight branches</td>
    <td align="right">97.3</td>
  </tr>
  <tr>
    <td align="left"><a href="https://doi.org/10.1007/978-3-031-80856-2_6">CLIVP-FER</a> (2025)</td>
    <td align="left">Frozen CLIP with a trained classifier</td>
    <td align="right">97.36</td>
  </tr>
  <tr>
    <td align="left">This work, linear probe</td>
    <td align="left">ViT-B/16, new classifier only</td>
    <td align="right">93.27</td>
  </tr>
  <tr>
    <td align="left">This work, full fine-tuning</td>
    <td align="left">ViT-B/16, all weights</td>
    <td align="right">97.55</td>
  </tr>
  <tr>
    <td align="left">This work, AdaptFormer</td>
    <td align="left">ViT-B/16, bottleneck branches</td>
    <td align="right">98.45</td>
  </tr>
  <tr>
    <td align="left"><b>This work, LoRA</b></td>
    <td align="left"><b>ViT-B/16, low-rank updates</b></td>
    <td align="right"><b>99.00</b></td>
  </tr>
</table>

## How it was tested

<img src="assets/folds.png" width="100%" alt="Ten-fold split of KMU-FED by consecutive blocks">

Each strategy was trained ten times, each time leaving out a different tenth of
the driver images and scoring on it. Images, augmentation, batch order, loss,
optimiser and the 60 training epochs were the same for all four. The learning
rate, the size of the added parts and the training epoch were chosen by accuracy
on the held-out images.

Keep in mind:

- The same drivers appear in training and test images, so the scores say nothing
  about new drivers, cameras or cars.
- KMU-FED has no labels for lighting or occlusion, so their effect was not measured.
- Time and memory were measured in training, not on in-car hardware.

## All settings, models and plots

<details>
<summary><b>All 18 settings and 181 trained models</b></summary>

Mean accuracy over ten folds. Bold marks the selected setting of each strategy.
The model of fold k never saw the images held out in that fold.

<table>
  <tr>
    <th width="160" align="left">Strategy</th>
    <th width="120" align="right">Learning rate</th>
    <th width="110" align="right">Added size</th>
    <th width="140" align="right">Weights trained</th>
    <th width="120" align="right">Accuracy (%)</th>
    <th width="350" align="left">Models, one per fold</th>
  </tr>
  <tr>
    <td align="left">Full fine-tuning</td>
    <td align="right">1e-5</td>
    <td align="right"></td>
    <td align="right">85,803,270</td>
    <td align="right">97.09</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-05/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left"><b>Full fine-tuning</b></td>
    <td align="right"><b>3e-5</b></td>
    <td align="right"></td>
    <td align="right"><b>85,803,270</b></td>
    <td align="right"><b>97.55</b></td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr3.0e-05/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">Full fine-tuning</td>
    <td align="right">1e-4</td>
    <td align="right"></td>
    <td align="right">85,803,270</td>
    <td align="right">96.82</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/full_ft/candidates/full_ft__lr1.0e-04/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">Linear probe</td>
    <td align="right">3e-4</td>
    <td align="right"></td>
    <td align="right">4,614</td>
    <td align="right">88.91</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-04/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">Linear probe</td>
    <td align="right">1e-3</td>
    <td align="right"></td>
    <td align="right">4,614</td>
    <td align="right">92.27</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr1.0e-03/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left"><b>Linear probe</b></td>
    <td align="right"><b>3e-3</b></td>
    <td align="right"></td>
    <td align="right"><b>4,614</b></td>
    <td align="right"><b>93.27</b></td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/linear_probe/candidates/linear_probe__lr3.0e-03/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">1e-4</td>
    <td align="right">width 64</td>
    <td align="right">1,194,246</td>
    <td align="right">95.82</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-04__bottleneck0064/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">3e-4</td>
    <td align="right">width 64</td>
    <td align="right">1,194,246</td>
    <td align="right">97.27</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr3.0e-04__bottleneck0064/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">1e-3</td>
    <td align="right">width 1</td>
    <td align="right">32,274</td>
    <td align="right">96.55</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0001/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">1e-3</td>
    <td align="right">width 16</td>
    <td align="right">308,934</td>
    <td align="right">98.18</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0016/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">AdaptFormer</td>
    <td align="right">1e-3</td>
    <td align="right">width 32</td>
    <td align="right">604,038</td>
    <td align="right">97.36</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0032/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left"><b>AdaptFormer</b></td>
    <td align="right"><b>1e-3</b></td>
    <td align="right"><b>width 64</b></td>
    <td align="right"><b>1,194,246</b></td>
    <td align="right"><b>98.45</b></td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/adaptformer/candidates/adaptformer__lr1.0e-03__bottleneck0064/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">LoRA</td>
    <td align="right">1e-4</td>
    <td align="right">rank 4</td>
    <td align="right">152,070</td>
    <td align="right">95.64</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-04__rank0004/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">LoRA</td>
    <td align="right">3e-4</td>
    <td align="right">rank 4</td>
    <td align="right">152,070</td>
    <td align="right">97.82</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr3.0e-04__rank0004/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left"><b>LoRA</b></td>
    <td align="right"><b>1e-3</b></td>
    <td align="right"><b>rank 4</b></td>
    <td align="right"><b>152,070</b></td>
    <td align="right"><b>99.00</b></td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0004/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">LoRA</td>
    <td align="right">1e-3</td>
    <td align="right">rank 8</td>
    <td align="right">299,526</td>
    <td align="right">98.82</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0008/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">LoRA</td>
    <td align="right">1e-3</td>
    <td align="right">rank 16</td>
    <td align="right">594,438</td>
    <td align="right">98.18</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0016/fold_09/best.ckpt">10</a></td>
  </tr>
  <tr>
    <td align="left">LoRA</td>
    <td align="right">1e-3</td>
    <td align="right">rank 32</td>
    <td align="right">1,184,262</td>
    <td align="right">98.00</td>
    <td align="left"><a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_00/best.ckpt">1</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_01/best.ckpt">2</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_02/best.ckpt">3</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_03/best.ckpt">4</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_04/best.ckpt">5</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_05/best.ckpt">6</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_06/best.ckpt">7</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_07/best.ckpt">8</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_08/best.ckpt">9</a> &nbsp;<a href="https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage2/lora/candidates/lora__lr1.0e-03__rank0032/fold_09/best.ckpt">10</a></td>
  </tr>
</table>

All of them start from the [FER+ model](https://huggingface.co/headless-start/parameter-efficient-dfer/blob/main/stage1/best.ckpt)
(343 MB). The files need no account to download and are licensed CC BY-NC 4.0.

</details>

<details>
<summary><b>More plots</b></summary>

#### Accuracy in each fold

<img src="assets/stage2_fold_accuracy.png" width="100%" alt="Accuracy in each held-out fold">

Fold 5 is hard for every strategy, and fold 8 for all but LoRA.

#### Recall for each expression

<img src="assets/stage2_per_class_recall.png" width="100%" alt="Recall by expression">

Disgust has the fewest images and the lowest recall for every strategy except
the linear probe, which does slightly worse on fear.

#### Choosing the learning rate

<img src="assets/stage2_learning_rate_sensitivity.png" width="100%" alt="Learning-rate search">

Three learning rates were tried for each strategy. Stars mark the chosen ones.

#### Choosing the size of the added parts

<img src="assets/stage2_capacity_sensitivity.png" width="100%" alt="Capacity search">

LoRA was tried at ranks 4, 8, 16 and 32. AdaptFormer was tried at bottleneck
widths 64, 32, 16 and 1, shown as the reduction factor ρ = 768 / width. The
smallest LoRA and the largest AdaptFormer scored highest.

#### Accuracy against trained weights

<img src="assets/stage2_parameter_efficiency.png" width="100%" alt="Accuracy against trained weights">

#### Training time and memory

<img src="assets/stage2_training_cost.png" width="100%" alt="Training time and memory">

Memory is shown only where the recorded peak was stable across the folds.

#### Storage for many adapted models

<img src="assets/adaptation_storage.png" width="100%" alt="Storage for up to fifty adapted models">

#### Training on KMU-FED

<img src="assets/stage2_training_curves.png" width="100%" alt="Accuracy and loss during training">

#### Training on FER+

<img src="assets/stage1_training_curves.png" width="100%" alt="FER+ training curves">

The learning rate 1e-5 and epoch 28 gave the best validation accuracy, 94.36 %,
and 93.21 % on the FER+ test images.

</details>

## Try it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Redraw the plots** from the recorded results in `results/`, without data or a GPU:

```bash
python plot_results.py --runs results/runs --recorded results/recorded --out figures
```

**Classify a cropped face** with a trained model:

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('headless-start/parameter-efficient-dfer', 'load_weights.py', local_dir='.')"
python load_weights.py face.jpg --method lora
```

<details>
<summary><b>Prepare the data and train from scratch</b></summary>

Python 3.11 and PyTorch 2.2. A CUDA GPU is used when there is one;
`search.py`, `train.py` and `visualise.py` also accept `--device cpu`. On one
NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) the FER+ search took about 16 hours and
the four KMU-FED searches about 20 hours together.

#### 1. Get the data

- [FER2013 images](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data) (`fer2013.csv`)
- [FER+ votes](https://github.com/microsoft/FERPlus) (`fer2013new.csv`)
- [KMU-FED](https://cvpr.kmu.ac.kr/KMU-FED.htm)

```bash
python prepare_ferplus.py --fer2013 /path/to/fer2013.csv --ferplus /path/to/fer2013new.csv --out data/ferplus
python prepare_kmufed.py --src /path/to/kmufed.zip --out data/kmufed_prepared
python preprocess_kmufed.py --src data/kmufed_prepared --out data/kmufed_cropped
```

FER+ is reduced to the six expressions KMU-FED has: angry, disgust, fear, happy,
sad and surprise.

#### 2. Train on FER+

```bash
python search.py ferplus --data data/ferplus --out runs/ferplus_search
python train.py ferplus-test --data data/ferplus --checkpoint runs/ferplus_search/best.ckpt --out runs/ferplus_test.json
```

This starts from timm's `vit_base_patch16_224.augreg_in21k_ft_in1k` and trains it
for 120 epochs at each of three learning rates. The validation split picks the
learning rate and the epoch; the test split is read once.

#### 3. Adapt to KMU-FED

```bash
python search.py kmufed --data data/kmufed_cropped --checkpoint runs/ferplus_search/best.ckpt --method lora --out runs/lora_search
```

Repeat it for `full_ft`, `linear_probe` and `adaptformer`, writing to
`runs/<method>_search`. Each search trains ten folds of 60 epochs per setting:
three learning rates, then LoRA ranks 4, 8, 16, 32 or AdaptFormer widths 1, 16,
32, 64 at the best one. That makes 18 settings and 180 models. Training uses
AdamW, a cosine schedule, batches of 32 and greyscale images with random flips,
affine transforms, blur and erasing. `--resume` continues an interrupted search.

#### 4. Plots and attention maps

```bash
python plot_results.py --runs runs --out figures
python visualise.py --dataset kmufed --data data/kmufed_cropped --runs runs
```

Training time, memory and loss curves need the extra records in
`results/recorded`, which this code does not write.

#### Load the trained models

[Hugging Face](https://huggingface.co/headless-start/parameter-efficient-dfer)
holds 181 checkpoints: the FER+ model and all ten folds of the 18 settings, each
with its scores and predictions. `load_weights.py` there loads any of them:

```python
import torch
from PIL import Image
from load_weights import CLASS_NAMES, build_transform, load_stage2

model = load_stage2("lora", fold=0)
# another setting: load_stage2("lora", fold=0, config="lora__lr1.0e-03__rank0016")
with Image.open("face.jpg") as image:
    x = build_transform()(image.convert("RGB"))[None]
with torch.inference_mode():
    print(CLASS_NAMES[model(x).argmax(1).item()])
```

The image must already be a face crop, like those `preprocess_kmufed.py` writes.
The model of fold k never saw the 110 images held out in that fold; its
`predictions.json` lists them.

</details>

## What is in here

<table>
  <tr>
    <th width="450" align="left">Files</th>
    <th width="550" align="left">Purpose</th>
  </tr>
  <tr>
    <td align="left"><code>prepare_ferplus.py</code>, <code>prepare_kmufed.py</code>, <code>preprocess_kmufed.py</code></td>
    <td align="left">Prepare the datasets and crop the faces</td>
  </tr>
  <tr>
    <td align="left"><code>data.py</code>, <code>experiment.py</code></td>
    <td align="left">Labels, image transforms, folds, search spaces</td>
  </tr>
  <tr>
    <td align="left"><code>methods.py</code></td>
    <td align="left">The four strategies</td>
  </tr>
  <tr>
    <td align="left"><code>train.py</code>, <code>search.py</code>, <code>optim.py</code>, <code>metrics.py</code>, <code>checkpoint.py</code></td>
    <td align="left">Training, searches, evaluation</td>
  </tr>
  <tr>
    <td align="left"><code>plot_results.py</code>, <code>visualise.py</code></td>
    <td align="left">Plots and attention maps</td>
  </tr>
  <tr>
    <td align="left"><code>results/</code></td>
    <td align="left">Scores, predictions and training curves of all 183 training runs</td>
  </tr>
</table>

## Citation

```bibtex
@mastersthesis{tiwari2026peft_dfer,
  author = {Ayush Tiwari},
  title  = {Parameter-Efficient Adaptation of Facial Expression Recognition Models for Driver Monitoring},
  school = {Brandenburgische Technische Universit{\"a}t Cottbus-Senftenberg},
  year   = {2026},
  url    = {https://github.com/headless-start/parameter-efficient-dfer}
}
```

## Credits and licence

Built on [timm](https://github.com/huggingface/pytorch-image-models),
[facenet-pytorch](https://github.com/timesler/facenet-pytorch),
[AdaptFormer](https://arxiv.org/abs/2205.13535) and
[LoRA](https://arxiv.org/abs/2106.09685). The folds follow
[DFER-GCViT](https://github.com/SAADI-Ibtissam/DFER-GCViT), the attention maps
[PE-CLIP](https://github.com/SAADI-Ibtissam/PE-CLIP).

The code is MIT-licensed (see [LICENSE](LICENSE), which includes the FER+
notice); the models are CC BY-NC 4.0. No dataset images are included; the
datasets keep their own terms.
