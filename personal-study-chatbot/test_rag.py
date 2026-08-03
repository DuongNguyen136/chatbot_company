from rag import (
    build_context,
    retrieve_documents,
)


question = input(
    "Nhập câu hỏi kiểm tra: "
)

items = retrieve_documents(
    question=question,
    top_k=4,
)

print(
    "\n===== KẾT QUẢ TRUY XUẤT =====\n"
)

for index, item in enumerate(
    items,
    start=1,
):
    print(
        f"\nKết quả {index}"
    )

    print(
        f"Nguồn: {item['source']}"
    )

    print(
        f"Trang: {item['page']}"
    )

    print(
        f"Distance: {item['distance']}"
    )

    print(
        item["content"][:500]
    )

print(
    "\n===== CONTEXT =====\n"
)

print(
    build_context(items)
)