from PIL import Image, ImageDraw

img = Image.open("logo.png").convert("RGBA")

# Make the image square
size = min(img.size)
left = (img.width - size) // 2
top = (img.height - size) // 2

img = img.crop((left, top, left + size, top + size))
img = img.resize((256, 256), Image.Resampling.LANCZOS)

# Create circular mask
mask = Image.new("L", (256, 256), 0)
draw = ImageDraw.Draw(mask)
draw.ellipse((0, 0, 255, 255), fill=255)

img.putalpha(mask)
img.save("favicon.png")