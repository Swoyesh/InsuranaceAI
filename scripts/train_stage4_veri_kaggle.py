"""Stage 4 — VeRi-776 embedding pretraining (Kaggle T4).

Trained 2026-07-15 on Kaggle T4 in ~3h 50min.
Final metrics on VeRi-776 test split (query=1678 vs gallery=11579):
    Epoch 10: mAP 45.0%  Rank-1 76.3%  Rank-5 88.1%
    Epoch 20: mAP 48.7%  Rank-1 79.9%  Rank-5 91.1%
    Epoch 30: mAP 64.0%  Rank-1 88.4%  Rank-5 95.1%

Checkpoint saved locally at checkpoints/stage4/model_veri_e30.pth.
This is the starting point for CarDD panel-pair fine-tune (see scripts/finetune_stage4_cardd_kaggle.py).

To reproduce: open a Kaggle notebook with GPU T4, attach the VeRi-776 dataset
(uploaded as swoyeshshrestha/veri-dataset), and paste each cell block below into
consecutive notebook cells. Not runnable locally — paths are Kaggle-specific.
"""

# ------------------------------------------------------------------------------------
# CELL 1 — Install torchreid
# ------------------------------------------------------------------------------------
# import subprocess
# subprocess.run(["pip", "install", "torchreid"], check=True)
# print("Installed")


# ------------------------------------------------------------------------------------
# CELL 2 — Verify VeRi-776 dataset path (Kaggle mounts attached datasets here)
# ------------------------------------------------------------------------------------
import os

VERI_ROOT = "/kaggle/input/datasets/swoyeshshrestha/veri-dataset/veri"
# Expected: image_train (~37778), image_query (~1678), image_test (~11579)


def verify_paths():
    print("Contents:", os.listdir(VERI_ROOT))
    print("image_train count:", len(os.listdir(os.path.join(VERI_ROOT, "image_train"))))
    print("image_query count:", len(os.listdir(os.path.join(VERI_ROOT, "image_query"))))
    print("image_test count:", len(os.listdir(os.path.join(VERI_ROOT, "image_test"))))


# ------------------------------------------------------------------------------------
# CELL 3 — Custom VeRi776 dataset class + register with torchreid
# ------------------------------------------------------------------------------------
import re
import glob

import torchreid
from torchreid.reid.data.datasets.dataset import ImageDataset


class VeRi776(ImageDataset):
    """VeRi-776 loader. Filenames encode identity + camera: <pid>_c<camid>_<ts>_<idx>.jpg"""

    dataset_dir = "veri"

    def __init__(self, root="", **kwargs):
        self.root = root
        self.dataset_dir = os.path.join(root, self.dataset_dir)

        self.train_dir = os.path.join(self.dataset_dir, "image_train")
        self.query_dir = os.path.join(self.dataset_dir, "image_query")
        self.gallery_dir = os.path.join(self.dataset_dir, "image_test")

        train = self.process_dir(self.train_dir, relabel=True)
        query = self.process_dir(self.query_dir, relabel=False)
        gallery = self.process_dir(self.gallery_dir, relabel=False)

        super().__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(os.path.join(dir_path, "*.jpg"))
        pattern = re.compile(r"([\d]+)_c([\d]+)")

        pid_container = set()
        for img_path in img_paths:
            fname = os.path.basename(img_path)
            pid, _ = map(int, pattern.search(fname).groups())
            if pid == -1:
                continue
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            fname = os.path.basename(img_path)
            pid, camid = map(int, pattern.search(fname).groups())
            if pid == -1:
                continue
            camid -= 1
            if relabel:
                pid = pid2label[pid]
            data.append((img_path, pid, camid))
        return data


def register_veri776():
    try:
        torchreid.reid.data.register_image_dataset("veri776", VeRi776)
        print("Registered as veri776")
    except ValueError:
        print("veri776 already registered, continuing")


# ------------------------------------------------------------------------------------
# CELL 4 — Build DataManager (root points to the PARENT of the "veri" folder)
# ------------------------------------------------------------------------------------
def build_datamanager():
    return torchreid.data.ImageDataManager(
        root="/kaggle/input/datasets/swoyeshshrestha/veri-dataset",
        sources="veri776",
        height=256,
        width=256,
        batch_size_train=64,
        batch_size_test=128,
        transforms=["random_flip", "random_crop"],
        num_instances=4,
        train_sampler="RandomIdentitySampler",
    )


# ------------------------------------------------------------------------------------
# CELL 5 — Build model, optimizer, LR scheduler, engine
# ------------------------------------------------------------------------------------
def build_engine(datamanager):
    model = torchreid.models.build_model(
        name="resnet50",
        num_classes=datamanager.num_train_pids,  # ~576 train pids
        loss="triplet",
        pretrained=True,  # ImageNet init
    ).cuda()

    optimizer = torchreid.optim.build_optimizer(model, optim="adam", lr=0.0003)
    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer, lr_scheduler="single_step", stepsize=20
    )

    engine = torchreid.engine.ImageTripletEngine(
        datamanager,
        model,
        optimizer=optimizer,
        margin=0.3,
        weight_t=1.0,
        weight_x=1.0,
        scheduler=scheduler,
    )
    return engine


# ------------------------------------------------------------------------------------
# CELL 6 — Train (30 epochs, eval every 10, saves checkpoint per eval)
# ------------------------------------------------------------------------------------
def train(engine):
    save_dir = "/kaggle/working/stage4_veri"
    os.makedirs(save_dir, exist_ok=True)
    engine.run(
        save_dir=save_dir,
        max_epoch=30,
        eval_freq=10,
        print_freq=100,
        test_only=False,
    )


# ------------------------------------------------------------------------------------
# Full sequence (paste into cells 2-6 in order):
#
#   verify_paths()
#   register_veri776()
#   datamanager = build_datamanager()
#   engine = build_engine(datamanager)
#   train(engine)
#
# Output: /kaggle/working/stage4_veri/model/model.pth.tar-30
# Download that file + save as new Kaggle dataset for reuse in CarDD fine-tune.
# ------------------------------------------------------------------------------------
