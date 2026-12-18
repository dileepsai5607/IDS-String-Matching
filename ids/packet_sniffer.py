try:
    from scapy.all import sniff, Raw
except:
    sniff = None

class PacketSniffer:
    def __init__(self, callback):
        self.callback = callback

    def start(self):
        if sniff is None:
            print("Scapy not installed.")
            return

        sniff(prn=self.process_packet, store=False)

    def process_packet(self, pkt):
        if Raw in pkt:
            payload = pkt[Raw].load.decode(errors="ignore")
            self.callback(payload)
