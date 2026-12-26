# RAG知识库分块策略

从基础规则到语义、主题与代理式分块

## 目录

1. 为什么要分块？
2. 理想的分块标准与常见参数
3. 分块策略：由浅到深
   - 基础分块：固定长度、递归字符、按句
   - 结构感知：Markdown、HTML、问答轮次
   - 语义分块与主题分块
   - 高级策略：小-大分块、代理式分块
   - 混合分块
4. 不同分块方式的优劣与适用场景
5. 如何选择最适合的分块策略？
6. 怎么判断分块结果好不好？
7. 总结

## 一、为什么要分块？

“垃圾进，垃圾出。”这句话在 AI 时代分量越来越重，放到 RAG 知识库上尤其贴切。喂进去的是垃圾数据，返回来的往往也只能是垃圾结果。模型再强，Prompt 调得再精，检索出来的内容如果不准确，答案还是不会准。检索算法和 Embedding 都优化过一轮，却忽略了最基础的分块，最后的效果一样好不了。不恰当的分块，本质上就是给模型喂垃圾；分块的质量，很大程度上决定了 RAG 性能的下限。

那为什么一定要分块？说到底有两个绕不开的原因。

第一是上下文的限制。大模型每次能接收的上下文窗口有限，整个知识库不可能一次装进去。如果不对知识分块，检索时就没法精准找到与问题对应的那一段，只能把一大段甚至一整篇材料塞给模型。这样不但 token 成本和延迟上去了，无关内容还会稀释关键信息，模型更容易漏掉条件、忘记前文，甚至一本正经地给出没有依据的回答。

第二是语义的完整度。分块不只是为了“装得下”，它本身就是向量检索的基本单位。Embedding 会把每一块单独压成一个向量，如果一句话被从中间切断，前半句和后半句分别落在两个向量里，哪一块都只保留了半截意思。问题来检索时，很难和某一块完整对上。好的分块，会尽量让每一块成为一个完整、独立的意思单元，这样向量才能更准确地表示它，也为后面的检索和生成打好基础。

## 二、理想的分块标准与常见参数

既然不是随便切几刀就行，那什么样的分块才算好？最核心的是平衡两件事：信息密度和上下文完整性。

一块里的信息要足够、要集中，不能切成一两个词、两三句话的碎渣，否则检索到了也答不全；同时，一块话又要尽量把意思说完整，别让一个条件、一个指代、一个结论落在隔壁块里。理想状态是：拿单独一块出来，意思基本能读懂；放回原文，又不会丢失它依赖的前提。

实际调参时，最常打交道的是两个参数：

- `chunk_size`：每块的最大长度。常见起步值有 256、512、1024，单位可能是 token，也可能是字符，取决于你用的是什么工具、什么模型。注意它是上限，不是精确长度：上限设成 100，有的块可能只有 95，文档最后一块剩 27 个字符也很正常。
- `chunk_overlap`：相邻两块重叠多少内容，通常先设为 `chunk_size` 的 10%～20%。比如 512 token 的块，可以先试 50 到 100 token 的重叠。它相当于在边界处留一条缓冲带，防止一个关键句、一个限定条件恰好被切在缝里，上一块看不全，下一块也接不上。

这两个数只是起手值，没有放之四海而皆准的标准答案。分块也不是越小越好，或者越大越好，关键是适合你手里的文档和要回答的问题。

## 三、分块策略：由浅到深

下面按原来的思路，由浅到深往下讲：先是基础分块，再是结构感知，然后是语义分块和主题分块，最后是小-大分块、代理式分块与混合分块。

每个策略后面都放一个 Python 最小示例。基础几类用 LangChain 的分块器，LDA 用 scikit-learn，代理式分块用大模型的结构化输出。为了直观，前面的长度都按字符来算；如果你的预算按 token 走，要把分块器的计长方式换成对应的 tokenizer。代码里的参数也是演示用的起点，不要当成硬规定。

下面的代码按 Python 3.11 和 LangChain 1.x 的接口写。哪个策略要跑，再装对应的依赖，没必要一上来把整套全家桶都塞进生产环境。

### 固定长度分块

固定长度分块是最基础的一种：设定一个块大，比如每 256 个字符，或者每 256 个 token，按顺序一刀一刀切下去。它不管句子，也不管段落，只认长度。实现简单、速度快，特别适合拿来当对照基线，或者处理格式非常规整的简单文本。

```python
def fixed_length_chunks(text: str, chunk_size: int = 256,
                        chunk_overlap: int = 32) -> list[str]:
    """按固定字符数切块，相邻块重叠 chunk_overlap 个字符。"""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("需要 0 <= chunk_overlap < chunk_size")
    step = chunk_size - chunk_overlap
    return [text[i:i + chunk_size]
            for i in range(0, len(text), step)]
```

### 递归字符分块

递归字符分块会挑更自然的地方下手，不是一上来就硬切。它会维护一组分隔符，按优先级一层层退让：先找段落之间的空行，段落内部再找换行，然后找句号、问号，实在找不到再按空格或单个字符切。LangChain 的 `RecursiveCharacterTextSplitter` 就是这种思路，默认一般按段落、换行、空格、字符的优先级来。

中文文本建议把常用标点也写进分隔符列表，否则遇到一整段没有换行的中文，可能很快就退到按空格甚至按字切了。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    keep_separator="end",
)
chunks = splitter.create_documents(
    [text],
    metadatas=[{"source": "操作手册.md"}],
)
```

### 按句分块

按句分块是把文本先拆成一句一句，再决定怎么装进块里。它可以每个句子单独成块，也可以把相邻的句子拼到一起，直到接近长度上限为止；块与块之间还可以留一两个重复句，保持衔接。对法律条文、新闻报道、规章制度这类句子边界清楚、本身写得也比较规范的文本，它往往比直接按字数切舒服得多。

中文可以按句号、问号、叹号这类句末标点分句；英文可以用 NLTK 的 `sent_tokenize`，但中文别直接拿 `nltk.punkt` 硬套，它对中文断句不太友好。下面是一个中文分句加上按长度装块的小例子：

```python
import re

def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?])", text)
    return [part.strip() for part in parts if part.strip()]

def sentence_chunks(text: str, max_chars: int = 300,
                    overlap_sentences: int = 1) -> list[str]:
    sentences = split_sentences(text)
    chunks, buf, size = [], [], 0
    for sentence in sentences:
        if buf and size + len(sentence) > max_chars:
            chunks.append("".join(buf))
            buf = buf[-overlap_sentences:] if overlap_sentences else []
            size = sum(len(s) for s in buf)
        buf.append(sentence)
        size += len(sentence)
    if buf:
        chunks.append("".join(buf))
    return chunks
```

这个方法假设每个句子本身不会超过 `max_chars`。真遇到特别长的句子，还是得再交给递归字符分块兜底。

### 结构感知分块

不少文档本来就有现成的结构：Markdown 的标题层级、HTML 的标签、产品手册的章节、客服记录的问答轮次。这些东西就是作者已经画好的内容边界，放着不用，非要按字数硬切，实在可惜。

按文档结构切，好处不只是“切得整齐”。标题、章节、说话人这些结构信息还能一起保留到元数据里，后面检索可以按章节过滤，也能顺着来源回去定位原文。常见的做法有按 Markdown 标题切、按 HTML 标题切，以及按对话轮次切。

先看 Markdown 和 HTML。LangChain 提供了 `MarkdownHeaderTextSplitter` 和 `HTMLHeaderTextSplitter`，它们会把各自的标题层级写进每个块的 metadata 里。

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
)

headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
md_docs = md_splitter.split_text(markdown_text)

headers = [("h1", "h1"), ("h2", "h2"), ("h3", "h3")]
html_splitter = HTMLHeaderTextSplitter(headers_to_split_on=headers)
html_docs = html_splitter.split_text(html_text)
```

`HTMLHeaderTextSplitter` 运行时还要装 `beautifulsoup4` 和 `lxml`，环境里缺了会直接报 `ImportError`。它按标题切出来的块也不一定短，遇到超长章节，同样要准备二次切分。

对话记录又是另一种结构。一问一答本来就是一个完整的小回合，最好一对一对地保留，再把若干回合放到同一个块里。比如每三轮对话作为一块，也可以调成两轮或者五轮。下面假设已经把日志解析成一组 `(用户, 助手)` 问答对：

```python
def dialogue_chunks(qa_pairs: list[tuple[str, str]],
                    rounds_per_chunk: int = 3) -> list[str]:
    chunks = []
    for start in range(0, len(qa_pairs), rounds_per_chunk):
        group = qa_pairs[start:start + rounds_per_chunk]
        chunks.append("\n".join(
            f"用户：{q}\n助手：{a}" for q, a in group
        ))
    return chunks
```

### 语义分块

字数和标点都不一定靠谱的时候，就只能看内容本身了。语义分块的想法很直接：先用 Embedding 模型把每个句子或小段转成向量，再比较相邻内容的相似度。意思还很连贯，就继续往下并；一旦相似度明显掉下来，说明这里可能换话题了，就在这个位置切一刀。

LangChain 的 `SemanticChunker` 就是这么做的。它先按句子拆开，再按设定的断点阈值合并。`breakpoint_threshold_type="percentile"` 表示按句间距离的百分位来找断点；`breakpoint_threshold_amount=70` 可以理解成：距离最大的那约 30% 的位置会被当作候选切点。数值越低，切得越碎；数值越高，切得越整。先从 70 左右开始试，再根据结果调，不要把它当成某个固定真理。

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5"
)
splitter = SemanticChunker(
    embeddings=embedding,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=70,
    sentence_split_regex=r"(?<=[。！？!?])(?=[^。！？!?])",
)
docs = splitter.create_documents([text])
```

这里有个小坑：`SemanticChunker` 默认的断句正则更偏英文，中文文本最好自己指定句末标点，不然它可能把一整段当成一句。示例里的正则只负责基础分句，遇到成对引号、英文缩写等情况还得换成更合适的句子切分器。语义分块的效果也很依赖 Embedding 模型的质量、阈值和文本本身的结构，免不了要拿真实语料反复试。

### 主题分块

语义分块比的是相邻句子的相似度，主题分块则站得更高一点：先用主题模型看文档在讲哪些主题，再按主题的变化来切。原稿里提到的是 LDA（Latent Dirichlet Allocation）主题模型。

它适合长文档的探索性分析，能帮你看到一篇文章大致从哪个主题转到哪个主题。但它的局限也很明显：结果不太稳定，主题数量、分词、停用词这些都要调，短文本上效果更容易飘，实际项目里用得比较少，不建议直接搬上生产环境。

下面这段用 scikit-learn 的 LDA 做演示：先给每个段落打上主导主题标签，再把连续同标签的段落拼成一个块。注意，中文要先分词、去掉停用词，再把词用空格连起来再喂给 `CountVectorizer`。

```python
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# paragraphs 是已经分好词的段落列表，词之间用空格隔开
def lda_topic_chunks(paragraphs, n_topics=5):
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X = vectorizer.fit_transform(paragraphs)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        learning_method="batch",
    )
    labels = lda.fit_transform(X).argmax(axis=1)

    chunks, buf, current = [], [], labels[0]
    for paragraph, label in zip(paragraphs, labels):
        if buf and label != current:
            chunks.append("\n".join(buf))
            buf = []
            current = label
        buf.append(paragraph)
    if buf:
        chunks.append("\n".join(buf))
    return chunks
```

### 小-大分块（Parent-Child）

切得小，检索准；切得大，上下文全。小-大分块干脆把这两个需求交给两层文档：小块负责被检索到，大块负责被送进大模型。

建索引时，把文档切成较小的子块，拿子块去做向量检索。一旦某个子块命中，却不把它直接交给模型，而是返回它对应的父文档，或者包含它的一整段、整节内容。这样既保留了小块在匹配上的精度，又补回了回答问题需要的上下文。这跟前面说的父文档检索器（ParentDocumentRetriever）是同一个思路。

LangChain 里有现成的 `ParentDocumentRetriever`。下面用 Chroma 当向量库演示，换成你项目里的 Qdrant、Milvus 或别的向量库也完全可以。

```python
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    collection_name="rag_parent_child_demo",
    embedding_function=embeddings,
)

child_splitter = RecursiveCharacterTextSplitter(chunk_size=200)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1200)
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=InMemoryStore(),
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

raw_doc = Document(page_content=text, metadata={"source": "制度手册.txt"})
retriever.add_documents([raw_doc])
results = retriever.invoke("试用期员工的转正流程是什么？")
```

这里 `chunk_size=200` 和 `1200` 只是示意。子块多小、父块多大，要看你的文档和问题；父块也不是越大越好，大到把无关内容都带进来，前面的精度优势就没了。

代码按 LangChain 1.x 的包路径写成：父文档检索器在 `langchain-classic` 里。如果你用的是 0.3.x 等旧版本，对应的导入路径通常是 `langchain.retrievers` 和 `langchain.storage`，装包前先核对一下版本，别把两套路径混着抄。

示例里的 `InMemoryStore` 只把父文档放在内存里，进程一重启就没了。演示跑通之后，生产环境要换成合适的持久化 docstore；否则子块索引还在，父文档却找不回来，问答照样会断。

### 代理式分块（Agentic Chunking）

再往前一步，就是让大模型直接参与分块。让模型读原文，根据语义判断哪些内容属于一个完整的“知识单元”，在哪儿切、怎么组织，都交给它决定。这样切出来的块，可能比固定规则或单纯的向量相似度更接近人理解文档的方式。

需要提醒的是，这种做法的质量和成本是绑在一起的：效果可能更细、更有条理，但调用大模型的费用和延迟也高，输出还不一定每次稳定。所以它更适合小规模、内容价值很高的知识库，比如核心科研文献、企业核心专利、重要政策文件等；普通业务知识库没必要一上来就用，生产环境更要慎重。

下面用 Pydantic 定义输出结构，让模型返回若干知识单元。`title` 和 `question` 还能顺手作为后面检索用的辅助信息。

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class KnowledgeUnit(BaseModel):
    title: str = Field(description="这块知识点的标题")
    question: str = Field(description="这块内容能回答的问题")
    content: str = Field(description="忠于原文的知识内容")

class KnowledgeUnits(BaseModel):
    units: list[KnowledgeUnit]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
extractor = llm.with_structured_output(KnowledgeUnits)

prompt = """你是一个严谨的文档分析师。请把原文拆成若干个独立的知识单元。
每个单元只讲清楚一个知识点，并保留原文的条件和限定语。
不要补充原文没有的信息。输出 title、question、content。
原文：
{text}
"""
result = extractor.invoke(prompt.format(text=text))
for unit in result.units:
    print(unit.title, unit.question, unit.content, sep="\n")
```

如果原文很长，超过模型一次能读的上下文，就要先用别的方法粗切成合适的段，再交给模型做代理式分块。另外，模型有可能漏掉条件、改动原意或者多编内容，实际使用时最好保留原文位置，做必要的校验。

### 混合分块

现实里的文档往往不止一种结构，也很少只适合一种切法。混合分块，就是把前面的策略组合起来用。

一个很实用的组合是“先按结构粗切，再按递归字符或语义细切”。先用 `MarkdownHeaderTextSplitter` 之类的工具按标题做第一轮切分，把章节边界和标题元数据保留下来；接着检查每一块的大小，超过阈值的，再用 `RecursiveCharacterTextSplitter` 或语义分块切一轮。这样既保留原文的结构，又不会让某一个章节动辄几千字、把检索粒度拖垮。

特别是技术白皮书、年报、长篇手册，或者同时包含文字、表格、代码的复杂文档，这种组合很合适。如果还有图片和表格，先完成 OCR、表格解析，把它们转成带标题或说明的 Markdown/HTML 文本，再做后面的分块；否则单靠文本分块器，处理不了图片里的内容。

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
sections = header_splitter.split_text(markdown_text)

fine_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=60,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    keep_separator="end",
)

hybrid_chunks = []
for section in sections:
    if len(section.page_content) <= 400:
        hybrid_chunks.append(section)
    else:
        hybrid_chunks.extend(fine_splitter.split_documents([section]))
```

这里第二步用的是递归字符分块，代价低、容易稳住。如果预算允许，也可以把它换成上一节的语义分块，切出来的边界可能更贴近话题变化。`split_documents` 会保留原文档的 metadata，所以二次切出来的小块依然知道自己在哪一章、哪一节。

## 四、不同分块方式的优劣与适用场景

策略没有十全十美。同一套切法，放在制度文件上可能很舒服，放到聊天记录上就可能一塌糊涂。下面把前面提到的几种方式放在一起，逐个说优点、缺点和适用场景。

### 固定长度分块

- 优点：实现最简单，速度快、成本低、结果可复现，拿来当基线非常合适。
- 缺点：完全不管语义和句子边界，容易把一句话、一个条件拦腰截断，丢掉上下文。
- 适用场景：格式规整、内容本身比较碎的简单文本；更适合做对照基线，不建议直接拿来处理复杂文档。

### 递归字符分块

- 优点：会优先在段落、换行、标点这些较自然的位置切，比固定长度更少破坏语义，同时实现简单、成本低。
- 缺点：本质还是规则驱动，并不真正理解内容；遇到没有标点的长句、超长 URL 或专有名词，最后仍然可能要硬切。使用前要针对语料调分隔符和块大小。
- 适用场景：通用首选。普通文章、说明文档、产品手册、混合语料都可以先用它跑基线。

### 按句分块

- 优点：以句子为单位，语义比较完整，粒度细；找具体条款、某个事实时命中更干净。
- 缺点：单句往往缺少前提和上下文，跨句推理、需要前后条件的问答容易答不全；特别长的句子仍然要再切。
- 适用场景：法律条文、新闻报道、规章制度、条款类文本；也适合作为小粒度检索单元，和其他策略配合。

### 结构感知分块

- 优点：利用文档自带的标题、标签和问答轮次，切出来的块更有上下文；还能保留章节、说话人这些 metadata，方便检索时过滤和来源追溯。
- 缺点：依赖原文结构规范。格式乱的文档、扫描件效果会打折；有的章节本身太长，有的标题下又只有一句话，块大小可能很不均匀，通常还要二次切分。
- 适用场景：Markdown、HTML 技术文档、产品手册、接口文档；有明确说话轮次的客服记录、访谈、会议纪要也很适合。

### 语义分块

- 优点：按内容的变化来找边界，能在没有标题的文章里识别话题转折，块内语义通常更连贯。
- 缺点：需要额外的 Embedding 计算，建库更慢、有成本；效果依赖 Embedding 模型、断点阈值和文本结构，要反复实验调参。
- 适用场景：没有清晰标题、话题转换又比较明显的长文章、访谈整理、会议转写等多主题文本。

### 主题分块（LDA）

- 优点：从主题分布的角度找边界，适合对长文档做粗略的主题划分和探索性分析。
- 缺点：需要设置主题数、预处理文本，结果不稳定，短文本上效果更差；调参成本高，原文也不推荐直接用于生产环境。
- 适用场景：长文档的主题演化分析、资料研究等探索性任务，不适合要求稳定复现的生产切分。

### 小-大分块

- 优点：用小块去检索，命中更精准；返回大块或父文档补充上下文，回答更有机会完整。它在检索精度和上下文完整度之间找了个折中。
- 缺点：要维护父文档和子文档的映射，存储和管理更复杂；父块太大同样会引入噪声、增加 token 成本，父子块的尺寸都要调。
- 适用场景：对问答质量要求高的系统，尤其是技术文档、法律条文、长手册等需要完整上下文的场景。

### 代理式分块

- 优点：让大模型判断语义边界和知识单元，有机会识别固定规则看不出来的结构；切出来的块质量高，还可以顺带生成标题、问题等辅助信息。
- 缺点：调用大模型，费用高、延迟长；输出稳定性受模型和 Prompt 影响，可能遗漏原文条件或擅自改写，需要校验和保留原文位置。长文档还可能超出模型上下文，要先粗切。
- 适用场景：小规模、高价值的知识库，比如科研文献、企业核心专利、重要政策材料；不建议拿去做大规模、频繁更新的日常切分。

### 混合分块

- 优点：把结构感知与递归字符或语义分块结合，既保留章节和元数据，又能控制块大小，处理真实世界复杂文档更稳。
- 缺点：步骤更多，要调的参数也更多，排查问题比单一方法麻烦；前面解析不准确，后面的元数据继承也会跟着错。
- 适用场景：结构较完整但内容很长的复杂文档，比如技术白皮书、年报、长篇产品手册，以及包含文字、表格、代码的混合文档。

## 五、如何选择最适合的分块策略？

没有哪一种分块策略是万能的，只有更适合你当前数据、业务和资源条件的选择。原稿里给了三个判断顺序，我觉得很实在：先看数据类型，再看业务需求，最后算成本账。

先说数据类型。结构化程度高的 Markdown、HTML、表单类文档，优先考虑结构感知；有明确说话轮次的客服、访谈记录，就按问答轮次切；没有标题和结构的普通长文本，可以从递归字符开始，话题转折明显的再试语义分块；长文档、复杂度高的文档，可以考虑混合分块。

再看业务需求。你更需要“查得准”，还是更需要“答得全”？查条款、查编号、查某个操作步骤，句子级或小块检索可能更利落；需要把前因后果讲清楚的高质量问答，就要考虑小-大分块，给模型足够的上下文；需要保留章节出处、按来源过滤的，可以从结构感知入手。

最后看计算资源和维护成本。规则切分便宜、快，也容易复现；语义分块通常要多跑一遍 Embedding，代理式分块则直接要调用大模型，成本和延迟都上去了。技术选型不能只看理论上限，还要看自己的预算和团队能不能维护。

更稳妥的落地方式，是用简单高效的方案先跑一个基线，比如递归字符分块加上合适的 overlap。接着看真实问题的失败样本：是句子被切碎了，还是上下文不够，还是结构丢了？再针对性地升级到更复杂的策略。一步一步来，比一上来堆满高级方案更容易找到问题，也更容易证明改动有没有用。

## 六、怎么判断分块结果好不好？

分块调得好不好，不能只看感觉，得回到检索和最终回答上来。原稿提到要看两个重点指标，但这里得把一个容易混的地方说清楚：常说的“命中率”和“召回率”不是一回事。

第一个是 `Hit@k`，可以理解为“前 k 个检索结果里有没有命中”。只要返回的前 k 块里至少有一块与问题相关、包含能帮助回答的证据，这次就算命中。它看的是有没有“找到”，不要求把所有相关证据都找回来，所以很适合快速看检索有没有着落。

第二个是 `Recall@k`，也就是召回率，重点是“相关的证据被找回了多少”。比如一个问题需要两段证据才能答完整，前 5 块只找回其中一段，Hit@5 可以算命中，但证据召回率只有 1/2。如果你只报“召回率 86%”，却不说 k 是多少、相关证据怎么定义，这个数其实没法比较。看召回率时还要一起看 `k` 和标准证据的切分口径。

第三个是回答正确率。检索找到材料，不代表最终答案就一定对。把分块方案换掉、其他条件保持不变，在同一套问答测试集上，让模型根据检索结果回答，再看答案是否和标准答案一致、完整。它检验的是从检索到生成的最终结果。

这三个指标可以放在一起看：命中率低，先查切块、Embedding 和检索；命中率高但召回率低，说明只有部分证据被找到，可能要扩大 k、做多路检索，或者调整父子块；检索指标都不错但回答正确率上不去，就不要再把锅全甩给分块，得检查上下文是否冲突、Prompt 是否合适、模型有没有按证据回答。固定同一批问题、同一个模型和同一份上下文预算，每次只改一个分块变量，结果才有比较的意义。

## 七、总结

分块不是什么高深的算法，但它绝对不是建库前顺手切一下的杂活。它往下决定 Embedding 能看到什么语义，往上影响检索能不能命中，也决定模型最终能拿到多少合适的上下文。原始文档选什么样的切法、`chunk_size` 和 `chunk_overlap` 怎么设、需不需要结构信息或父子文档，这些都要结合数据特点、业务需求和成本来定。

没有万能的分块方案，先跑基线，再做评估，再迭代。把分块这一关打好，后面的检索优化和生成才有一个可靠的地基。
