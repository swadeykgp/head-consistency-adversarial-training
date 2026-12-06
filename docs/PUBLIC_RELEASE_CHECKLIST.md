# Public release checklist

Before pushing this repository publicly:

- [ ] Verify the paper-facing architecture names/checkpoint mapping described in `REPOSITORY_STATUS.md`.
- [ ] Add or document the exact pretrained checkpoint acquisition procedure.
- [ ] Confirm that every checkpoint/model file you plan to redistribute has an appropriate license.
- [ ] Choose and add a code license (MIT/BSD/Apache/GPL/etc. as appropriate to your ownership and institutional policy).
- [ ] Replace local Google Drive paths in your own run configuration or document your preferred folder layout.
- [ ] Verify dataset download/citation instructions against the official OSCD and SYSU-CD sources.
- [ ] Run the smoke tests in the three primary scripts.
- [ ] Run one small end-to-end test before claiming reproduction of the full paper numbers.
- [ ] If you include result CSVs, mark whether they are exact published outputs or retained intermediate artifacts.
