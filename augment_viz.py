import cv2
from torchvision import transforms

tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(0.5,0.5,0.5),
    transforms.RandomHorizontalFlip(),
])

def visualize(img):
    for i in range(5):
        aug = tf(img)
        cv2.imshow("aug", cv2.cvtColor(np.array(aug), cv2.COLOR_RGB2BGR))
        cv2.waitKey(500)