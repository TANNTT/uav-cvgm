# PeerJ rev1, DOT 2: ke hoach chot truoc khi chay (03/12/2026)

- Muc dich: tang so don vi ghep cap (fold x seed) tu 6 len 12 de kiem dinh Holm co du suc.
  Dot 1: fold 0 x seed {0, 42, 2024} va fold 1..3 x seed 0 (6 don vi).
  Dot 2 them: fold 1..3 x seed {42, 2024} (6 don vi). Tong 12 don vi.
- Seed 42 va 2024 la hai seed da dung trong ban cong bo cho fold 0, chon truoc, khong chon theo ket qua.
- Phuong phap: dung danh sach va cau hinh cua dot 1 (rev1_queue.sh muc 1 va 2), khong doi tham so nao.
  zero_shot, fixed_aug, BN (val200, testtime), FT ngan (full_short, freeze_backbone, head_only),
  HPO (cvgm, rs, tpe 8 tham so), E3 goc.
- Phan tich: ho so sanh va hieu chinh Holm nhu rev1_stats.py tai commit nay, tren 12 don vi.
  Khong bo don vi nao sau khi xem ket qua. Viec LOI duoc chay lai cung tham so va ghi ro trong bai.
- Uoc tinh GPU: khoang 3,1 ngay sau khi dot 1 xong.
