"""列出原生参数及其语义证据契约，不加载权重或读取语料。"""
import json
from basics.controls import registration_control, registry, registry_hash


def main() -> None:
    print(json.dumps({**registry(), 'registry_hash': registry_hash(),
                      'registration_control': registration_control()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
