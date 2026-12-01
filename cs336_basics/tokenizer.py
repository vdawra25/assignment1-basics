from collections.abc import Iterable
from collections.abc import Iterator
import ast
import regex as re
import time
import pprint
class Tokenizer:
    def __init__(self, vocab:dict[int, bytes],merges: list[tuple[bytes, bytes]],special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.specialTokens = special_tokens if special_tokens is not None else []
        self.specialTokens.sort(key = len, reverse=True)
        self.maxSpecialTokenLen = 0
        self.get_special_token_map()
        self.rev = {v: k for k, v in vocab.items()}
        self.TextSize = 1000
        self.next = ""
        self.remaining = ""
        self.pre_token_cache = dict()     # pre-token (str) -> list of encoded ids

    def get_special_token_map(self):
        self.special_token_map = dict()
        for special_token in self.specialTokens:
            self.maxSpecialTokenLen = max(self.maxSpecialTokenLen, len(special_token))
            special_token_bytes = special_token.encode("utf-8")
            for pos, bytes in self.vocab.items():
                if bytes == special_token_bytes:
                    self.special_token_map[special_token] = pos
                    break

    @classmethod
    def from_files(self, vocab_filepath:str, merges_filepath:str, special_tokens: list[str] | None = None):
        with open(vocab_filepath) as f:
            data = ast.literal_eval(f.read())
            vocab = data['vocab_values']
            self.vocab = dict()
            for i, val in enumerate(vocab):
                self.vocab[i+1] = val

        with open(merges_filepath) as f:
            data = ast.literal_eval(f.read())
            self.merges = data['merges']   

        return self(self.vocab, self.merges, special_tokens)     

    def encode_document(self, text:str) -> list[int]:
        SKIP = "SKIP"
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pre_tokens = re.findall(PAT, text)
        res = list()
        debug = False
        for pre_token in pre_tokens:
            if pre_token in self.pre_token_cache:
                res.extend(self.pre_token_cache[pre_token])
                continue
            pre_token_bytes = pre_token.encode("utf-8")
            pre_token_bytes1 = list()
            for k in range(len(pre_token_bytes)):
                pre_token_bytes1.append(bytes([pre_token_bytes[k]]))
            for merge in self.merges:
                first = merge[0]
                second = merge[1]
                inHand = pre_token_bytes1[0]
                inHand_idx = -1
                for k in range(len(pre_token_bytes1)):
                    # if debug:
                    #     print(pre_token_bytes1[k])
                    if pre_token_bytes1[k] == SKIP:
                        continue

                    if inHand_idx == -1:
                        inHand_idx = k
                        inHand = pre_token_bytes1[k]
                        continue

                    if inHand == first and pre_token_bytes1[k] == second:
                        # print("merge => ", merge)
                        # print(pre_token_bytes1[inHand_idx], pre_token_bytes1[k])
                        pre_token_bytes1[inHand_idx] = first + second
                        pre_token_bytes1[k] = SKIP
                        inHand_idx = -1
                        continue

                    inHand_idx = k    
                    inHand = pre_token_bytes1[k]
            pre_token_ids = list()
            for k in range(len(pre_token_bytes1)):
                if pre_token_bytes1[k] == SKIP:
                    continue
                pre_token_ids.append(self.rev[pre_token_bytes1[k]])
            self.pre_token_cache[pre_token] = pre_token_ids
            res.extend(pre_token_ids)

        return res
                        
    def encode(self, text: str) -> list[int]:
        # This can be optmized by just encoding pre-tokens once
        res = list()
        outputs = [text]
        pattern = "|".join(re.escape(token) for token in self.specialTokens)
        if len(pattern) > 0:
            pattern = "(" + pattern + ")"

        if len(pattern) > 0:
            outputs = re.split(pattern, text)
        for output in outputs:
            if output in self.special_token_map:
                res.append(self.special_token_map[output])
                continue
            res += self.encode_document(output)    
        return res

    def obtainFromIter(self, iterator):
        if self.remaining == "":
            nextItem = next(iterator, None)
            if nextItem is None:
                return nextItem
            self.remaining = nextItem
        val =  self.remaining[0]    
        if len(self.remaining) > 1:
            self.remaining = self.remaining[1:]    
        else:
            self.remaining = ""  

        return val    


    def obtainFromIterFull(self, iterator):
        if self.remaining == "":
            return next(iterator, None)   
        val = self.remaining
        self.remaining = ""      
        return val

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        it = iter(iterable)
        done = False
        debug = True
        while True:

            size = 0
            text = self.next
            while size < self.TextSize:
                nextText = self.obtainFromIterFull(it)
                if nextText is None:
                    done = True
                    break
                text+=nextText
                size+=len(nextText)
            if debug:
                print("text till maxSize =>", text, len(text))
            PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
            subText = text
            for k in range(len(text)-1):
                x= k+1
                if len(re.findall(PAT, text[-x:])) > 1:
                    subText = text[-x+1:]
                    break


            if  debug:
                print("text after backward iteration =>", subText, len(subText)) 

            curr = ""        
            while True:
                nextText = self.obtainFromIter(it)
                if nextText is None:
                    text = text + curr
                    break
                curr += nextText
                if len(re.findall(PAT, subText + curr)) > 1:
                    if debug:
                        print("text extended to complete chunk =>",curr)
                    specialTokenFound = False
                    maxLen = self.maxSpecialTokenLen
                    pattern = "|".join(re.escape(token) for token in self.specialTokens)
                    newCurr = ""
                    for _ in range(maxLen - len(curr)):
                        nextText = self.obtainFromIter(it)
                        if nextText is None:
                            break
                        newCurr += nextText
                        if len(re.findall(pattern, subText + curr +newCurr)) == 1:
                            if debug:
                                print("text extended to find special token =>", newCurr)
                            specialTokenFound = True
                            text = text + curr +  newCurr
                            break
                    if specialTokenFound is False:
                        if len(curr) > 0:
                            text = text + curr[:-1]
                            self.next = curr[-1:] + newCurr
                    if debug:
                        print(specialTokenFound)        
                    break            

            ids = self.encode(text)
            # print(text, len(text), text[900:1000])
            # print("========================================================================================================")
            # print(self.next)
            # print("========================================================================================================")
            # print(ids)
            # print("****************************************************************************************************************")
            yield from ids
            if done is True:
                break
            debug = False


    def decode(self, ids: list[int]) -> str:
        bytes_list = [self.vocab[idx] for idx in ids]
        encoded = b"".join(bytes_list)
        return encoded.decode("utf-8","replace")




def TimeEncodeDecode():
    dataPath = "data/TinyStoriesV2-GPT4-train.txt"
    data = ""
    with open(dataPath, "r") as f:
        data = f.read()
    tokenizer = Tokenizer.from_files("/Users/vaibhav/Desktop/cs336/assignment-1/assignment1-basics/tests/_snapshots/tiny_stories_full1.txt","/Users/vaibhav/Desktop/cs336/assignment-1/assignment1-basics/tests/_snapshots/tiny_stories_full1.txt",["<|endoftext|>"])
    startTime = time.time()
    output = tokenizer.encode(data)
    endTime = time.time()
    print("time for encode =>", endTime - startTime)
    with open("tests/_snapshots/tiny_stories_encoded.txt", "w") as f:
         pprint.pprint(output, stream=f)
    print("count of encoded tokens =>", len(output))
    print("count of bytes =>", len(data))    
    print("compression ratio =>", len(data)/len(output)) 


if __name__ == "__main__":
    TimeEncodeDecode()