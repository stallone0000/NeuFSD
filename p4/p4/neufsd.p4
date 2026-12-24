#include <core.p4>
#include <tna.p4>

#include "common/headers.p4"
#include "common/utils.p4"
#include "common/params.p4"

#define NEUFSD_BUCKET_NUM 8192
#define NEUFSD_ARRAY_SIZE 131072
#define NEUFSD_ARRAY_INDEX_LEN 17
#include "common/neufsd_filter.p4"

struct metadata_t {
    bit<32> ports;
    bit<1> track;
}

struct header_t {
    ethernet_h  ethernet;
    ipv4_h      ipv4;
}

parser SwitchIngressParser(
        packet_in pkt,
        out header_t hdr,
        out metadata_t ig_md,
        out ingress_intrinsic_metadata_t ig_intr_md) {
    TofinoIngressParser() tofino_ig_parser;

    state start {
        tofino_ig_parser.apply(pkt, ig_intr_md);
        transition parse_ethernet;
    }

    state parse_ethernet {
        pkt.extract(hdr.ethernet);
        transition select (hdr.ethernet.ether_type) {
            ETHERTYPE_IPV4 : parse_ipv4;
            default : reject;
        }
    }

    state parse_ipv4 {
        pkt.extract(hdr.ipv4);
        ig_md.track = 0;
        transition select(hdr.ipv4.ihl, hdr.ipv4.frag_offset, hdr.ipv4.protocol) {
            (5, 0, IP_PROTOCOLS_TCP): read_ports;
            (5, 0, IP_PROTOCOLS_UDP): read_ports;
            default: accept;
        }
    }
    state read_ports {
        ig_md.ports = pkt.lookahead<bit<32>>();
        ig_md.track = 1;
        transition accept;
    }
}

control SwitchIngressDeparser(
        packet_out pkt,
        inout header_t hdr,
        in metadata_t ig_md,
        in ingress_intrinsic_metadata_for_deparser_t ig_intr_dprsr_md) {
    apply {
        pkt.emit(hdr.ethernet);
        pkt.emit(hdr.ipv4);
    }
}

control SwitchIngress(
        inout header_t hdr,
        inout metadata_t ig_md,
        in ingress_intrinsic_metadata_t ig_intr_md,
        in ingress_intrinsic_metadata_from_parser_t ig_intr_prsr_md,
        inout ingress_intrinsic_metadata_for_deparser_t ig_intr_dprsr_md,
        inout ingress_intrinsic_metadata_for_tm_t ig_intr_tm_md) {
    NeuFSDUpdate() update;
    BypassEgress() bypass_egress;
    action forward(PortId_t port) {
        ig_intr_tm_md.ucast_egress_port = port;
    }
    apply {
        if (hdr.ipv4.isValid()) {
            if (ig_md.track == 1) {
                update.apply(hdr.ipv4.src_addr ++ ig_md.ports[31:16] ++
                             hdr.ipv4.dst_addr ++ ig_md.ports[15:0] ++ hdr.ipv4.protocol);
            }

            forward(DST_PORT);
            bypass_egress.apply(ig_intr_tm_md);
        }
    }
}

Pipeline(SwitchIngressParser(),
         SwitchIngress(),
         SwitchIngressDeparser(),
         EmptyEgressParser(),
         EmptyEgress(),
         EmptyEgressDeparser()) pipe;

Switch(pipe) main;
