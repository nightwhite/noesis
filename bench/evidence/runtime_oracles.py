"""Independent full-byte reference, outside all measured intervals. Little-endian v1."""
import struct

SEED = 106
MASK = (1<<64)-1
SIZES = {"ring":8*1048576, "lz4":1048576, "csv":4194304}


def input_bytes(case, size):
    if case=="csv":
        row = b'42,"'+b'x'*82+b',""a""\r\nend",true\r\n'
        n,tail=divmod(size,len(row))
        return row*n + (b"x"*(tail-1)+b"\n" if tail else b"")
    if case=="lz4":
        out=bytearray()
        i=0
        while len(out)<size:
            out.extend(f"ts={i+SEED:08} host=xeon-042 svc=noesis-router status=200 telemetry payload\n".encode())
            i+=1
        return bytes(out[:size])
    if case=="ring":
        if size%8:
            raise ValueError("unaligned message file")
        out,state=bytearray(size),SEED
        for off in range(0,size,8):
            state ^= (state<<13)&MASK
            state ^= state>>7
            state ^= (state<<17)&MASK
            struct.pack_into("<Q",out,off,state)
        return bytes(out)
    raise ValueError("unknown case: "+case)


def layout(case,n):
    if case=="lz4":
        return {"scratch_bytes":4096*4,"scratch_init":"poisoned; 4096 u32 zeros inside call","dst_bytes":2*n+16}
    if case=="ring":
        return {"ring_bytes":8192,"ring_init":"zero","dst_bytes":n,"cursor":1000,"burst":64}
    if case=="csv":
        return {"dst_bytes":4*n,"dst_init":"zero"}
    raise ValueError("unknown case: "+case)


def validate_layout(case,n,observed):
    if observed!=layout(case,n):
        raise ValueError(case+": buffer contract mismatch")


def encode_block(src):
    """Repository's greedy block format, not the LZ4 interchange format."""
    out,last=bytearray(),{}
    def literals(start,end):
        for i in range(start,end,128):
            chunk=src[i:min(i+128,end)]
            out.append(len(chunk)-1)
            out.extend(chunk)
    pos=anchor=0
    while len(src)>=12 and pos<len(src)-8:
        word=src[pos:pos+4]
        slot=((int.from_bytes(word,"little")*2654435761)&0xffffffff)>>20
        prev=last.get(slot)
        last[slot]=pos
        if prev is None or pos-prev>65535 or src[prev:prev+4]!=word:
            pos+=1
            continue
        n=4
        while n<min(131,len(src)-pos) and src[pos+n]==src[prev+n]:
            n+=1
        literals(anchor,pos)
        out.extend(struct.pack("<BH",128+n-4,pos-prev))
        pos+=n
        anchor=pos
    literals(anchor,len(src))
    return bytes(out)


def decode_block(data,limit):
    out=bytearray()
    pos=0
    while pos<len(data):
        tag=data[pos]
        pos+=1
        if tag<128:
            end=pos+tag+1
            if end>len(data) or len(out)+tag+1>limit:
                raise ValueError("invalid literal")
            out.extend(data[pos:end])
            pos=end
        else:
            dist=int.from_bytes(data[pos:pos+2],"little")
            n=tag-128+4
            if pos+2>len(data) or not 0<dist<=len(out) or len(out)+n>limit:
                raise ValueError("invalid match")
            pos+=2
            for _ in range(n):
                out.append(out[-dist])
    return bytes(out)


def canonical(case,src):
    if case=="lz4":
        return encode_block(src)
    if case=="csv":
        tape,quoted,rows=bytearray(),False,0
        for i,c in enumerate(src):
            if c==34:
                quoted=not quoted
            elif not quoted and c in (44,10):
                rows+=c==10
                tape.extend(struct.pack("<I",i|((c==10)<<31)))
        return struct.pack("<Q",(rows<<32)|(len(tape)//4))+tape
    if case=="ring":
        slots=[0]*1024
        chk=0x9e3779b97f4a7c15
        for i,(v,) in enumerate(struct.iter_unpack("<Q",src)):
            slots[(1000+i)%1024]=v
            chk=(((chk<<7)&MASK)|(chk>>57))^v
        return struct.pack("<Q",chk)+src+struct.pack("<1024Q",*slots)
    raise ValueError("unknown case: "+case)


def verify(case: str, input_bytes: bytes, output_bytes: bytes) -> None:
    if case=="lz4" and decode_block(output_bytes,len(input_bytes))!=input_bytes:
        raise ValueError("full round-trip differs")
    if canonical(case,input_bytes)!=output_bytes:
        raise ValueError(case+": full output differs")
