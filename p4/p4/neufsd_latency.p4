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

header bridge_md_h {
    bit<32> ingress_time;
}

header latency_h {
    bit<32> latency;
}

struct header_t {
    bridge_md_h bridge_md;
    ethernet_h  ethernet;
    ipv4_h      ipv4;
    latency_h   latency;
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
        pkt.emit(hdr.bridge_md);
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

            hdr.bridge_md.setValid();
            hdr.bridge_md.ingress_time = (bit<32>)ig_intr_prsr_md.global_tstamp;
            
            forward(DST_PORT);
            //bypass_egress.apply(ig_intr_tm_md);
        }
    }
}

parser SwitchEgressParser(
        packet_in pkt,
        out header_t hdr,
        out metadata_t eg_md,
        out egress_intrinsic_metadata_t eg_intr_md) {
    TofinoEgressParser() tofino_eg_parser;

    state start {
        tofino_eg_parser.apply(pkt, eg_intr_md);
        transition parse_bridge_md;
    }

    state parse_bridge_md {
        pkt.extract(hdr.bridge_md);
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
        transition parse_latency;
    }

    state parse_latency {
        pkt.extract(hdr.latency);
        transition accept;
    }
}

control SwitchEgress(
        inout header_t hdr,
        inout metadata_t eg_md,
        in egress_intrinsic_metadata_t eg_intr_md,
        in egress_intrinsic_metadata_from_parser_t eg_intr_md_from_prsr,
        inout egress_intrinsic_metadata_for_deparser_t eg_intr_dprs_md,
        inout egress_intrinsic_metadata_for_output_port_t eg_intr_oport_md) {
    apply {
        if (hdr.ipv4.isValid()) {
            hdr.latency.setValid();
            bit<32> ingress_time = hdr.bridge_md.ingress_time;
            bit<32> egress_time = (bit<32>)eg_intr_md_from_prsr.global_tstamp;
            bit<32> latency = egress_time - ingress_time;
            hdr.latency.latency = latency;
            hdr.bridge_md.setInvalid();
        }
    }
}

control SwitchEgressDeparser(
        packet_out pkt,
        inout header_t hdr,
        in metadata_t eg_md,
        in egress_intrinsic_metadata_for_deparser_t eg_intr_dprsr_md) {
    apply {
        pkt.emit(hdr.ethernet);
        pkt.emit(hdr.ipv4);
        pkt.emit(hdr.latency);
    }
}

Pipeline(SwitchIngressParser(),
         SwitchIngress(),
         SwitchIngressDeparser(),
         SwitchEgressParser(),
         SwitchEgress(),
         SwitchEgressDeparser()) pipe;

Switch(pipe) main;
