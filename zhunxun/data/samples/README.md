# 样例视频

`vtest.avi` 来自 OpenCV 官方 samples（`samples/data/vtest.avi`），是一段
768×576、10 fps、约 79.5 秒的固定机位室外通道视频，用于最小链路联调：

- 来源：https://github.com/opencv/opencv/tree/master/samples/data
- SHA256：`45CDDC9490BE69345CBDAB64CA583BE65987E864CA408038E648DB99E10516CF`
- 用途：随源码和 Windows 版提供，供离线演示与测试，不参与通道占用准确性评测。
- 演示：在“导入分析”页点“使用样例视频”，会自动选用 `rules.demo.json` 对应规则（3 秒停留，6 秒冷却，1 秒间隔，不做空场比对）。

准确性评测用 2 段另行标注的自拍视频。其余素材用于连续运行测试，不能用作召回率分母。
