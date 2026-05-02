# WRITE/catchup_extract_10

**Model**: `claude-haiku-4-5-20251001`

---

## Prompt

```
You are analyzing papers for a literature review.

Research question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

Below are the themes and their assigned papers. For each theme, identify the key ideas
(findings, methods, arguments) that emerge from its papers.

### Theme: Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
Existing ideas:
  - SOFT wraps pre-trained vision transformers to extract object-centric embeddings from attention patterns, enabling manipulation policies to outperform standard transformer representations without additional training.
  - Lan-o3dp conditions diffusion models on 3D point clouds of task-relevant objects to predict collision-free trajectories, achieving 68.7% success on RoboCasa tasks with only 40 demonstrations.
  - SimToolReal trains a single RL policy on procedurally generated tool primitives to achieve zero-shot dexterous manipulation across diverse real-world tools without task-specific engineering.
  - LiLo-VLA decouples transport from interaction using object-centric VLAs, enabling zero-shot long-horizon manipulation with robust failure recovery through dynamic replanning.
  - GROOT builds object-centric 3D representations with transformer-based policies and segmentation correspondence models to generalize across background changes, viewpoint shifts, and novel objects.
  - Benchmarks object-centric visual representations against global and dense encoders, showing superior generalization under visual distribution shifts including lighting, texture, and distractors.
  - PCDP segments functional parts using foundation models and trains diffusion-based primitive skills on part-centric representations, composing them with VLMs for articulated object manipulation.
  - Proposes Disentangled Slot Attention to separate scene-dependent pose attributes from scene-independent appearance and shape, enabling object identification across diverse visual contexts.
  - Combines self-supervised object-centric pretraining with latent action policy optimization to mitigate visual distractors when learning from internet video, reducing negative effects by 50%.
  - Empirically investigates whether unsupervised object-centric representation pretraining improves sample efficiency and out-of-distribution generalization in image-based reinforcement learning.

Papers:
  [https://openalex.org/W2161236525] "Efficient Inference in Fully Connected CRFs with Gaussian Edge Potentials" by Philipp Krähenbühl, Vladlen Koltun (2012)
    Abstract: Most state-of-the-art techniques for multi-class image segmentation and labeling use conditional random fields defined over pixels or image regions. While region-level models often feature dense pairwise connectivity, pixel-level models are considerably larger and have only permitted sparse graph structures. In this paper, we consider fully connected CRF models defined on the complete set of pixels in an image. The resulting graphs have billions of edges, making traditional inference algorithms impractical. Our main contribution is a highly efficient approximate inference algorithm for fully connected CRF models in which the pairwise edge potentials are defined by a linear combination of Gaussian kernels. Our experiments demonstrate that dense connectivity at the pixel level substantially improves segmentation and labeling accuracy.
  [https://openalex.org/W2194775991] "Deep Residual Learning for Image Recognition" by Kaiming He, Xiangyu Zhang, Shaoqing Ren (2016)
    Abstract: Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers - 8× deeper than VGG nets [40] but still having lower complexity. An ensemble of these residual nets achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task. We also present analysis on CIFAR-10 with 100 and 1000 layers. The depth of representations is of central importance for many visual recognition tasks. Solely due to our extremely deep representations, we obtain a 28% relative improvement on the COCO object detection dataset. Deep residual nets are foundations of our submissions to ILSVRC & COCO 2015 competitions1, where we also won the 1st places on the tasks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation.
  [https://openalex.org/W2799140957] "ShapeStacks: Learning Vision-Based Physical Intuition for Generalised Object Stacking" by Oliver Groth, Fabian B. Fuchs, Ingmar Posner (2018)
  [https://openalex.org/W2964242760] "Scaling Egocentric Vision: The "Equation missing" Dataset" by Dima Damen, Hazel Doughty, Giovanni Maria Farinella (2018)
  [https://openalex.org/W2964846271] "GENESIS: Generative Scene Inference and Sampling with Object-Centric Latent Representations" by Martin Engelcke, Adam R. Kosiorek, Ōiwi Parker Jones (2019)
    Abstract: Generative latent-variable models are emerging as promising tools in robotics and reinforcement learning. Yet, even though tasks in these domains typically involve distinct objects, most state-of-the-art generative models do not explicitly capture the compositional nature of visual scenes. Two recent exceptions, MONet and IODINE, decompose scenes into objects in an unsupervised fashion. Their underlying generative processes, however, do not account for component interactions. Hence, neither of them allows for principled sampling of novel scenes. Here we present GENESIS, the first object-centric generative model of 3D visual scenes capable of both decomposing and generating scenes by capturing relationships between scene components. GENESIS parameterises a spatial GMM over images which is decoded from a set of object-centric latent variables that are either inferred sequentially in an amortised fashion or sampled from an autoregressive prior. We train GENESIS on several publicly available datasets and evaluate its performance on scene generation, decomposition, and semi-supervised learning.
  [https://openalex.org/W2981344907] "Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning" by Tianhe Yu, Deirdre Quillen, Zhanpeng He (2019)
    Abstract: Meta-reinforcement learning algorithms can enable robots to acquire new skills much more quickly, by leveraging prior experience to learn how to learn. However, much of the current research on meta-reinforcement learning focuses on task distributions that are very narrow. For example, a commonly used meta-reinforcement learning benchmark uses different running velocities for a simulated robot as different tasks. When policies are meta-trained on such narrow task distributions, they cannot possibly generalize to more quickly acquire entirely new tasks. Therefore, if the aim of these methods is to enable faster acquisition of entirely new behaviors, we must evaluate them on task distributions that are sufficiently broad to enable generalization to new behaviors. In this paper, we propose an open-source simulated benchmark for meta-reinforcement learning and multi-task learning consisting of 50 distinct robotic manipulation tasks. Our aim is to make it possible to develop algorithms that generalize to accelerate the acquisition of entirely new, held-out tasks. We evaluate 7 state-of-the-art meta-reinforcement learning and multi-task learning algorithms on these tasks. Surprisingly, while each task and its variations (e.g., with different object positions) can be learned with reasonable success, these algorithms struggle to learn with multiple tasks at the same time, even with as few as ten distinct training tasks. Our analysis and open-source environments pave the way for future research in multi-task learning and meta-learning that can enable meaningful generalization, thereby unlocking the full potential of these methods.
  [https://openalex.org/W3006398608] "Learning to See before Learning to Act: Visual Pre-training for Manipulation" by Yen-Chen Lin, Andy Zeng, Shuran Song (2020)
    Abstract: Does having visual priors (e.g. the ability to detect objects) facilitate learning to perform vision-based manipulation (e.g. picking up objects)? We study this problem under the framework of transfer learning, where the model is first trained on a passive vision task (i.e., the data distribution does not depend on the agent’s decisions), then adapted to perform an active manipulation task (i.e., the data distribution does depend on the agent’s decisions). We find that pre-training on vision tasks significantly improves generalization and sample efficiency for learning to manipulate objects. However, realizing these gains requires careful selection of which parts of the model to transfer. Our key insight is that outputs of standard vision models highly correlate with affordance maps commonly used in manipulation. Therefore, we explore directly transferring model parameters from vision networks to affordance prediction networks, and show that this can result in successful zero-shot adaptation, where a robot can pick up certain objects with zero robotic experience. With just a small amount of robotic experience, we can further fine-tune the affordance model to achieve better results. With just 10 minutes of suction experience or 1 hour of grasping experience, our method achieves ∼ 80% success rate at picking up novel objects.
  [https://openalex.org/W3009561768] "Improved Baselines with Momentum Contrastive Learning" by Xinlei Chen, Haoqi Fan, Ross Girshick (2020)
    Abstract: Contrastive unsupervised learning has recently shown encouraging progress, e.g., in Momentum Contrast (MoCo) and SimCLR. In this note, we verify the effectiveness of two of SimCLR's design improvements by implementing them in the MoCo framework. With simple modifications to MoCo---namely, using an MLP projection head and more data augmentation---we establish stronger baselines that outperform SimCLR and do not require large training batches. We hope this will make state-of-the-art unsupervised learning research more accessible. Code will be made public.
  [https://openalex.org/W3035060554] "Bootstrap your own latent: A new approach to self-supervised Learning" by Jean-Bastien Grill, Florian Strub, Florent Altché (2020)
    Abstract: We introduce Bootstrap Your Own Latent (BYOL), a new approach to self-supervised image representation learning. BYOL relies on two neural networks, referred to as online and target networks, that interact and learn from each other. From an augmented view of an image, we train the online network to predict the target network representation of the same image under a different augmented view. At the same time, we update the target network with a slow-moving average of the online network. While state-of-the art methods rely on negative pairs, BYOL achieves a new state of the art without them. BYOL reaches $74.3\%$ top-1 classification accuracy on ImageNet using a linear evaluation with a ResNet-50 architecture and $79.6\%$ with a larger ResNet. We show that BYOL performs on par or better than the current state of the art on both transfer and semi-supervised benchmarks. Our implementation and pretrained models are given on GitHub.
  [https://openalex.org/W3094502228] "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" by Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov (2020)
    Abstract: While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks. When pre-trained on large amounts of data and transferred to multiple mid-sized or small image recognition benchmarks (ImageNet, CIFAR-100, VTAB, etc.), Vision Transformer (ViT) attains excellent results compared to state-of-the-art convolutional networks while requiring substantially fewer computational resources to train.
  [https://openalex.org/W3159481202] "Emerging Properties in Self-Supervised Vision Transformers" by Mathilde Caron, Hugo Touvron, Ishan Misra (2021)
    Abstract: In this paper, we question if self-supervised learning provides new properties to Vision Transformer (ViT) [16] that stand out compared to convolutional networks (convnets). Beyond the fact that adapting self-supervised methods to this architecture works particularly well, we make the following observations: first, self-supervised ViT features contain explicit information about the semantic segmentation of an image, which does not emerge as clearly with supervised ViTs, nor with convnets. Second, these features are also excellent k-NN classifiers, reaching 78.3% top-1 on ImageNet with a small ViT. Our study also underlines the importance of momentum encoder [26], multi-crop training [9], and the use of small patches with ViTs. We implement our findings into a simple self-supervised method, called DINO, which we interpret as a form of self-distillation with no labels. We show the synergy between DINO and ViTs by achieving 80.1% top-1 on ImageNet in linear evaluation with ViT-Base.
  [https://openalex.org/W3171007011] "Exploring Simple Siamese Representation Learning" by Xinlei Chen, Kaiming He (2021)
    Abstract: Siamese networks have become a common structure in various recent models for unsupervised visual representation learning. These models maximize the similarity between two augmentations of one image, subject to certain conditions for avoiding collapsing solutions. In this paper, we report surprising empirical results that simple Siamese networks can learn meaningful representations even using none of the following: (i) negative sample pairs, (ii) large batches, (iii) momentum encoders. Our experiments show that collapsing solutions do exist for the loss and structure, but a stop-gradient operation plays an essential role in preventing collapsing. We provide a hypothesis on the implication of stop-gradient, and further show proof-of-concept experiments verifying it. Our "SimSiam" method achieves competitive results on ImageNet and downstream tasks. We hope this simple baseline will motivate people to rethink the roles of Siamese architectures for unsupervised representation learning. Code is made available. <sup xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">1</sup>
  [https://openalex.org/W3204171527] "Localizing Objects with Self-Supervised Transformers and no Labels" by Oriane Siméoni, Gilles Puy, Huy V. Vo (2021)
    Abstract: Localizing objects in image collections without supervision can help to avoid expensive annotation campaigns. We propose a simple approach to this problem, that leverages the activation features of a vision transformer pre-trained in a self-supervised manner. Our method, LOST, does not require any external object proposal nor any exploration of the image collection; it operates on a single image. Yet, we outperform state-of-the-art object discovery methods by up to 8 CorLoc points on PASCAL VOC 2012. We also show that training a class-agnostic detector on the discovered objects boosts results by another 7 points. Moreover, we show promising results on the unsupervised object discovery task. The code to reproduce our results can be found at https://github.com/valeoai/LOST.
  [https://openalex.org/W3205786327] "Ego4D: Around the World in 3,000 Hours of Egocentric Video" by Kristen Grauman, Andrew Westbury, Eugene H. Byrne (2022)
    Abstract: We introduce Ego4D, a massive-scale egocentric video dataset and benchmark suite. It offers 3,670 hours of dailylife activity video spanning hundreds of scenarios (household, outdoor, workplace, leisure, etc.) captured by 931 unique camera wearers from 74 worldwide locations and 9 different countries. The approach to collection is designed to uphold rigorous privacy and ethics standards, with consenting participants and robust de-identification procedures where relevant. Ego4D dramatically expands the volume of diverse egocentric video footage publicly available to the research community. Portions of the video are accompanied by audio, 3D meshes of the environment, eye gaze, stereo, and/or synchronized videos from multiple egocentric cameras at the same event. Furthermore, we present a host of new benchmark challenges centered around understanding the first-person visual experience in the past (querying an episodic memory), present (analyzing hand-object manipulation, audio-visual conversation, and social interactions), and future (forecasting activities). By publicly sharing this massive annotated dataset and benchmark suite, we aim to push the frontier of first-person perception. Project page: https://ego4d-data.org/
  [https://openalex.org/W3213836217] "iBOT: Image BERT Pre-Training with Online Tokenizer" by Jinghao Zhou, Wei, Chen, Huiyu Wang (2021)
    Abstract: The success of language Transformers is primarily attributed to the pretext task of masked language modeling (MLM), where texts are first tokenized into semantically meaningful pieces. In this work, we study masked image modeling (MIM) and indicate the advantages and challenges of using a semantically meaningful visual tokenizer. We present a self-supervised framework iBOT that can perform masked prediction with an online tokenizer. Specifically, we perform self-distillation on masked patch tokens and take the teacher network as the online tokenizer, along with self-distillation on the class token to acquire visual semantics. The online tokenizer is jointly learnable with the MIM objective and dispenses with a multi-stage training pipeline where the tokenizer needs to be pre-trained beforehand. We show the prominence of iBOT by achieving an 82.3% linear probing accuracy and an 87.8% fine-tuning accuracy evaluated on ImageNet-1K. Beyond the state-of-the-art image classification results, we underline emerging local semantic patterns, which helps the models to obtain strong robustness against common corruptions and achieve leading results on dense downstream tasks, eg., object detection, instance segmentation, and semantic segmentation.

For each theme, produce:
1. A list of key IDEAS — each is a one-sentence finding or argument that could become a paragraph in the review
2. For each idea, list which papers support it (by their ID)

Rules:
- Each idea should be supported by at least 1 paper
- Merge similar findings into a single idea rather than creating duplicates
- Aim for 3-8 ideas per theme (fewer for themes with few papers)
- Ideas should be analytical claims, not paper summaries
- Focus on the most important and well-supported findings

Output ONLY a JSON object:
{
  "themes": [
    {
      "theme_name": "...",
      "ideas": [
        {"text": "one-sentence idea", "paper_ids": ["id1", "id2"]},
        ...
      ]
    },
    ...
  ]
}
```

## Response

```
```json
{
  "themes": [
    {
      "theme_name": "Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.",
      "ideas": [
        {
          "text": "Dense spatial connectivity at pixel level substantially improves segmentation and labeling accuracy compared to sparse graph models.",
          "paper_ids": ["W2161236525"]
        },
        {
          "text": "Deep residual architectures enable learning of complex hierarchical visual features by allowing training of substantially deeper networks (up to 152 layers).",
          "paper_ids": ["W2194775991"]
        },
        {
          "text": "Unsupervised object-centric generative models can decompose scenes into interpretable object components and generate novel scenes by capturing relationships between objects.",
          "paper_ids": ["W2964846271"]
        },
        {
          "text": "Visual representation pre-training from passive vision tasks transfers effectively to active manipulation, improving generalization and sample efficiency through affordance prediction.",
          "paper_ids": ["W3006398608"]
        },
        {
          "text": "Self-supervised learning methods (contrastive, bootstrapping, and masked prediction approaches) produce strong transferable visual representations competitive with supervised models.",
          "paper_ids": ["W3009561768", "W3035060554", "W3171007011", "W3159481202"]
        },
        {
          "text": "Vision Transformers trained with self-supervision naturally capture semantic segmentation and object structure information through attention mechanisms without explicit pixel-level labels.",
          "paper_ids": ["W3094502228", "W3159481202", "W3204171527"]
        },
        {
          "text": "ViT attention activation patterns enable unsupervised object discovery and localization without external region proposals or class labels.",
          "paper_ids": ["W3159481202", "W3204171527"]
        },
        {
          "text": "Masked image modeling with online semantic tokenization produces robust representations with strong performance on dense prediction tasks including segmentation.",
          "paper_ids": ["W3213836217"]
        },
        {
          "text": "Large-scale egocentric video datasets provide rich observations of hand-object manipulation and interaction patterns across diverse real-world scenarios.",
          "paper_ids": ["W2964242760", "W3205786327"]
        },
        {
          "text": "Multi-task reinforcement learning benchmarks reveal that state-of-the-art algorithms struggle to generalize across multiple distinct manipulation tasks despite sufficient task diversity.",
          "paper_ids": ["W2981344907"]
        }
      ]
    }
  ]
}
```
```
