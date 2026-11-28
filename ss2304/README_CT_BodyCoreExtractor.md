# スキルゼミ課題 SS230X-02

[日本語](#日本語) | [English](#english)

## 日本語

## 課題名：CT画像の体幹抽出

氏名：金子慧士

## 開発環境

- MacOS ver Ventura 13.3.1


## 実行方法

```sh
cd src
python3 CT_BodyCoreExtractor.py
```



### 使い方
```python
    CT_data_dir_path = '../data/ChestCT/ChestCT.mhd'
    ct_3d = CT3DImageProcesser(CT_data_dir_path)
    thresholded_3D_image = ct_3d.thresholding_3D_image(ct_3d.image_array, -100, 200)
    morphology_3D_image = ct_3d.morphological_3D_operations(thresholded_3D_image)
    labeled_3D_img = ct_3d.larger_connected_component3D(morphology_3D_image)

    # Read mhd file
    data_read = MetaDataRead('../data/ChestCT/ChestCT.mhd')
    mhd_dict = data_read.read_as_dict()
    # Changing the output file name and element type
    mhd_dict['ElementDataFile'] = 'ss2304-02.raw'

    # Write raw file
    writer = MetaImageWriter('../data/ChestCT')
    # Change 3D_img to property data type
    data_type = writer.get_data_type(mhd_dict['ElementType'])
    writer.save_as_metaimage(image_data=labeled_3D_img.astype(data_type), header_info_dic=mhd_dict, save_file_name='ss2304-02')
```
- CT3DImageProcesserのコンストラクタの引数には入力するMHDファイルのパスを指定する
- 以下は CT3DImageProcesserのメソッドの説明である
- thresholding_3D_image : 画像の二値化
- morphological_3D_operations : モルフォロジー処理
- larger_connected_component3D : ラベリングを行う
- 以上で画像処理は終了である
- mhdファイルに書き込む際には，ファイル名とMetaImageWriterクラスのget_data_typeから得たデータタイプの変換を行う
- その後，mhd, rawファイルを作成

## English

### Trunk extraction from CT volumes

Originally developed on macOS Ventura 13.3.1. The script uses ITK to read the input MetaImage volume.

```sh
cd src
python3 CT_BodyCoreExtractor.py
```

The example reads `../data/ChestCT/ChestCT.mhd`. Update that path in the script for your volume.

1. Create a `CT3DImageProcesser` with the path to the input MHD file.
2. Use `thresholding_3D_image` to create a binary mask. The example uses limits of −100 and 200.
3. Run `morphological_3D_operations`, then use `larger_connected_component3D` to retain the largest connected component.
4. Read the original header with `MetaDataRead`, update `ElementDataFile` and convert the mask to the data type returned by `MetaImageWriter.get_data_type`.
5. Save the result with `MetaImageWriter.save_as_metaimage`. The example writes `ss2304-02.mhd` and `ss2304-02.raw`.
