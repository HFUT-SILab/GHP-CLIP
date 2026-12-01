# Introduction
Zero-shot 3D anomaly detection aims to identify and localize anomalies in unseen object categories without accessing their training samples. Existing prompt-based methods often align global and local visual features with shared normal and abnormal text embeddings, without explicitly specializing the prompts for global structural deviations and subtle local defects. In this paper, we propose GHP-CLIP, a geometry-guided hierarchical prompting framework that models anomalies at two complementary semantic levels. Specifically, we develop Geometry-Guided Dual-Prompt Learning (GDL) to condition parent-level prompts on global shape features and the child-level abnormal prompt on local defect cues extracted from point clouds. To promote functional specialization across the two prompt levels, we introduce Asymmetric Joint Volume Supervision (AJVS), which prioritizes classification supervision at the parent level and segmentation supervision at the child level. Moreover, to capture joint cross-modal interactions beyond pairwise similarity, AJVS introduces a kernelized volume-ranking objective that encourages global and local visual features to span smaller joint volumes with label-consistent hierarchical text embeddings than with label-swapped ones. During inference, we independently encode multi-view geometric and color renderings, match the resulting global and local visual features against both prompt levels, and employ Cross-Granularity Score Fusion (CSF) to obtain stream-specific predictions, which are then fused to produce sample-level anomaly scores and 3D point-level anomaly maps. Experimental results on the MVTec3D-AD and Eyecandies datasets show that GHP-CLIP supports both anomaly recognition and localization, while maintaining a certain degree of generalization across different datasets.

## Prepare Dataset

Download the original datasets: [MVTec3D-AD](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad), [Eyecandies](https://eyecan-ai.github.io/eyecandies/).

The rendering images follow [PointAD](https://github.com/zqhang/PointAD). You can use the rendering data provided by PointAD, or generate them with PointAD's code.

Generate the color rendering images through `./data_preprocess`.

## Generate the dataset JSON

Generate dataset json for training:

```bash
cd generate_dataset_json
bash generate_training_datasets_class_specific.sh
bash generate_training_datasets_eye_class_specific.sh
```

Generate dataset json for testing:

```bash
bash generate_training_datasets_whole.sh
bash generate_training_datasets_eye_whole.sh
```

Change `root=` at the end of each python script to your dataset path.

## Download Pretrained Weight

Download the CLIP weights pretrained by OpenAI [[ViT-L-14-336px.pt](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)].

Download the PointNet++ initial weights [[best_model.pth](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth)]

Put them to `./pretrained_weights/`.

## Create Environments

```bash
conda create -n ghpclip python=3.9
conda activate ghpclip
pip install -r requirements.txt
```

## Train and Test

Training and test are included in `train.sh`. Change the data path and run this script:

```bash
bash train.sh
```

For cross-dataset test (train on MVTec3D-AD, test on Eyecandies):

```bash
bash test_cross_dataset.sh
```

