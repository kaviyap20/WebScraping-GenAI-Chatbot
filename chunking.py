
# Read scraped data

with open("data.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Set chunk size
chunk_size = 900

# Divide text into chunks
chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# Display chunks
for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}:")
    print(chunk)

# Save chunks
with open("chunks.txt", "w", encoding="utf-8") as file:
    for chunk in chunks:
        file.write(chunk + "\n\n")

print("\nChunking completed successfully!")
