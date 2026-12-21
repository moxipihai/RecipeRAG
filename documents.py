import hashlib
from src.config import BASE, MODEL, local_key, message
import streamlit as st
from src.documents import (
    SAMPLE_PATH,
    answer_question,
    create_embeddings,
    create_store,
    read_file,
    source_name,
    split_documents,
)

st.title("文档问答")


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return create_embeddings()


with st.sidebar:
    st.header("① 选择学习资料")
    sample = st.checkbox("使用示例文档", value=True)
    uploads = st.file_uploader(
        "上传 PDF / TXT / Markdown",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    st.caption("PDF 需要包含可提取文字；扫描件先做 OCR。")
    st.header("② 分块与检索")
    size = st.slider("分块长度", 200, 1000, 500, 100)
    overlap = st.slider("重叠长度", 0, 180, 80, 20)
    top_k = st.slider("检索片段数", 1, 5, 3)
    st.header("③ 大模型设置（可选）")
    enable_llm = st.checkbox("启用在线模型生成回答", value=False)
    if enable_llm:
        st.warning("提问和检索片段会发送给DeepSeek。请勿使用敏感或无权共享的资料。")
        base_url = BASE
        model = st.text_input("模型名称", value=MODEL)
        saved = local_key() if base_url.strip() == BASE else ""
        if saved:
            st.caption("已读取本机 DeepSeek 密钥")
        api_key = saved or st.text_input(
            "API Key",
            type="password",
            help="仅在当前页面会话中使用，不会写入项目文件。",
        )

files = []
if sample:
    files.append((SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()))
files.extend((f.name, f.getvalue()) for f in uploads or [])
if not files:
    st.info("请在左侧选择示例文档或上传文件。")
    st.stop()

fingerprint = hashlib.sha256()
for name, content in files:
    fingerprint.update(name.encode("utf-8"))
    fingerprint.update(content)
fingerprint.update(f"{size}:{overlap}".encode())
key = fingerprint.hexdigest()
if st.session_state.get("index_key") != key:
    try:
        with st.spinner(
            "正在解析文档、加载中文向量模型并构建索引，首次运行可能需要一段时间…"
        ):
            documents = []
            for name, content in files:
                documents.extend(read_file(name, content))
            chunks = split_documents(documents, size, overlap)
            store = create_store(chunks, get_embeddings())
        st.session_state.index_key = key
        st.session_state.index_store = store
        st.session_state.index_chunks = chunks
    except Exception as exc:
        st.error(f"构建索引失败：{type(exc).__name__}：{exc}")
        st.stop()

st.success(
    f"索引已构建：{len(files)} 个文件，{len(st.session_state.index_chunks)} 个文本片段。"
)
with st.expander("查看分块示例，理解文档如何进入向量库"):
    st.text(st.session_state.index_chunks[0].page_content)
    st.caption("来源：" + source_name(st.session_state.index_chunks[0]))

question = st.text_input("输入问题", placeholder="例如：蓝莓酱用了多少克蓝莓？")
if st.button("检索并回答", type="primary"):
    if not question.strip():
        st.warning("请先输入问题。")
        st.stop()
    try:
        hits = st.session_state.index_store.similarity_search_with_score(
            question, k=top_k
        )
    except Exception as exc:
        st.error(f"检索失败：{type(exc).__name__}：{exc}")
        st.stop()
    if enable_llm:
        if not all([base_url.strip(), model.strip(), api_key.strip()]):
            st.warning("请填写完整的接口地址、模型名称和密钥；下方仍可查看检索结果。")
        else:
            try:
                with st.spinner("正在请求在线模型…"):
                    answer = answer_question(
                        question,
                        hits,
                        api_key=api_key.strip(),
                        base_url=base_url.strip(),
                        model=model.strip(),
                    )
                st.subheader("模型回答")
                st.write(answer)
            except Exception as exc:
                st.error(f"模型调用失败（{type(exc).__name__}）。{message(exc)}")
    else:
        st.info("当前为检索学习模式。启用在线模型并填写密钥后可生成回答。")
    st.subheader("检索片段及来源")
    st.caption(
        "分数是向量余弦相似度，不是事实正确率。即使问题无答案，也可能返回不相关片段。"
    )
    for i, (doc, score) in enumerate(hits, 1):
        with st.expander(
            f"[{i}] {source_name(doc)} · 相似度 {score:.3f}", expanded=True
        ):
            st.text(doc.page_content)
