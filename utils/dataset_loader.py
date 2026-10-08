def load_packet_dataset(path):
    packets = []
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            packets.append(line.strip())
    return packets
