"""列出原生参数及其语义证据契约，不加载权重或读取语料。"""
import json
import argparse
from basics.controls import registration_control, registry, registry_hash


def main() -> None:
    parser = argparse.ArgumentParser(description='查看版本化声区和原生控制合同，不加载模型或数据')
    parser.add_argument('--revision', type=int, choices=(2,), default=2, help='新正式程序只支持2；旧声库使用2.3.5独立产品')
    revision = parser.parse_args().revision
    print(json.dumps({**registry(revision), 'registry_hash': registry_hash(revision),
                      'registration_control': registration_control(revision)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
