import cv2
import imagehash
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def compare_images(img_path1, img_path2):
    """
    返回两张图片的综合相似度（0-1，越接近1越相似）
    同时返回 pHash 相似度和 SSIM 相似度
    """
    # -------- pHash 相似度 --------
    img1 = Image.open(img_path1)
    img2 = Image.open(img_path2)

    hash1 = imagehash.phash(img1)
    hash2 = imagehash.phash(img2)

    phash_similarity = 1 - (hash1 - hash2) / len(hash1.hash) ** 2

    # -------- SSIM 相似度 --------
    img1_cv = cv2.imread(img_path1, cv2.IMREAD_GRAYSCALE)
    img2_cv = cv2.imread(img_path2, cv2.IMREAD_GRAYSCALE)

    # 确保尺寸相同
    if img1_cv.shape != img2_cv.shape:
        raise ValueError("两张图片尺寸不一致！")

    ssim_similarity, _ = ssim(img1_cv, img2_cv, full=True)

    # -------- 综合相似度 --------
    # 这里可以加权平均，默认权重相等
    overall_similarity = (phash_similarity + ssim_similarity) / 2

    return {
        "overall_similarity": overall_similarity,
        "phash_similarity": phash_similarity,
        "ssim_similarity": ssim_similarity
    }


# -------- 使用示例 --------
if __name__ == "__main__":
    img1_path = "../1.jpg"
    img2_path = "../3.jpg"

    result = compare_images(img1_path, img2_path)
    print("综合相似度:", result["overall_similarity"])
    print("pHash相似度:", result["phash_similarity"])
    print("SSIM相似度:", result["ssim_similarity"])
