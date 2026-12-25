import SwiftUI

struct WakePreview: View {
    @Environment(\.dismiss) private var dismiss
    let alarm: Alarm
    @State private var final = false
    @State private var seconds = 0
    private var accent: Color { final ? .red : .accent }

    var body: some View {
        ScrollView {
            VStack(spacing: 16) {
                Text("미리보기").font(.caption).foregroundStyle(Color.muted)
                Text(final ? "데드라인에 도달했어요" : "좋은 아침이에요").font(.system(size: 26, weight: .bold))
                Text(final ? "지금 일어나야 할 시간이에요" : "알람이 울리는 중")
                    .font(.subheadline).foregroundStyle(Color.muted)
                if let deadline = alarm.deadline {
                    Button { final = true } label: {
                        Text(String(format: "%02d:%02d", final ? 0 : seconds / 60, final ? 0 : seconds % 60))
                            .font(.system(size: 96, weight: .medium)).minimumScaleFactor(0.5)
                            .monospacedDigit().foregroundStyle(final ? Color.red : Color.ink)
                    }.accessibilityLabel("데드라인 화면 미리보기")
                    Text(final ? "데드라인 도달" : "마감까지 남은 시간").font(.subheadline)
                    ProgressView(value: final ? 1 : 1 - Double(seconds) / Double(max(1, (alarm.grace ?? 0) * 60)))
                        .tint(accent)
                    HStack {
                        Text(Alarm.time(alarm.wake))
                        Spacer()
                        Text(Alarm.time(deadline)).foregroundStyle(.red)
                    }.font(.subheadline)
                } else {
                    Text(Alarm.time(alarm.wake)).font(.system(size: 92, weight: .medium))
                }
                if !alarm.reason.isEmpty {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("나에게 남긴 기상 이유").font(.caption).foregroundStyle(Color.muted)
                        Text(alarm.reason).font(.headline)
                    }.frame(maxWidth: .infinity, minHeight: 98, alignment: .topLeading).padding(18)
                        .background(Color.white.opacity(0.55), in: RoundedRectangle(cornerRadius: 22))
                }
                HStack {
                    Image(final ? "VerificationStatus451" : "VerificationStatus")
                    Text("기상 확인 대기 중").font(.headline)
                }.padding(.top, 24)
                Text("침대에서 일어난 뒤 확인해 주세요.").font(.subheadline)
                Button("일어났어요") { dismiss() }
                    .font(.headline).foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 60)
                    .background(final ? Color(red: 0.58, green: 0.14, blue: 0.13) : .accent, in: Capsule())
                    .padding(.top, 20)
                if final {
                    Text("마감 후에는 다시 울리기를 사용할 수 없어요.").font(.caption)
                } else if alarm.allowSnooze {
                    Button("\(alarm.snooze)분 뒤 다시 울리기") { dismiss() }
                        .frame(maxWidth: .infinity, minHeight: 44).background(Color.panel, in: Capsule())
                }
            }.padding(18)
        }.foregroundStyle(Color.ink)
            .background {
                if final {
                    LinearGradient(colors: [.white, Color(red: 0.96, green: 0.91, blue: 0.89), Color(red: 0.85, green: 0.35, blue: 0.3)],
                                   startPoint: .top, endPoint: .bottom).ignoresSafeArea()
                } else { Ivory() }
            }
            .task {
                guard let grace = alarm.grace else { return }
                seconds = grace * 60
                while seconds > 0 && !final {
                    do { try await Task.sleep(for: .seconds(1)) } catch { return }
                    seconds -= 1
                }
                final = true
            }
    }
}
