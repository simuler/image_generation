import torch
from torchvision import transforms, io
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

def merge_images(image_list, output_path, padding=2, nrow=None):
    # 1. 将 list 转为 4D Tensor: (B, C, H, W)
    imgs_tensor = torch.stack(image_list)

    # 2. 使用 make_grid 生成网格
    # nrow 控制每行多少张
    grid = make_grid(imgs_tensor, nrow=nrow if nrow else int(len(image_list)**0.5), padding=padding)

    # 3. 保存为 JPG
    grid_uint8 = (grid * 255).byte()
    io.write_jpeg(grid_uint8, output_path)
    
    print(f"合并完成！已保存至: {output_path}")


# 执行加噪
if __name__ == "__main__":
    # 请确保 landscape.jpg 在当前目录下
    image_path = "../landscape.jpg"
    img = io.read_image(image_path).float() / 255.0
    std = 0.15
    mean = 0.0
    noise = torch.randn_like(img) * std + mean
    noisy_image_list = []
    erase_image_list = []
    
    # encoder
    for index in range(4):    
        img = img + noise
        noisy_image_list.append(img)

    # decoder
    for index in range(4):    
        img = img - noise
        erase_image_list.append(img)

    merge_images(noisy_image_list, "noisy_image_list.png")
    merge_images(erase_image_list, "erase_noisy_image_list.png")