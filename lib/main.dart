import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart';

void main() => runApp(const MyApp());

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        primarySwatch: Colors.green,
        scaffoldBackgroundColor: const Color(0xFFA5D6A7),
      ),
      home: const ImageClassifierPage(),
    );
  }
}

class ImageClassifierPage extends StatefulWidget {
  const ImageClassifierPage({super.key});

  @override
  State<ImageClassifierPage> createState() => _ImageClassifierPageState();
}

class _ImageClassifierPageState extends State<ImageClassifierPage> {
  File? _imageFile;
  String? _prediction;
  int? _predictedIndex;

  final picker = ImagePicker();
  late Interpreter _interpreter;
  late List<String> _labels;

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    _interpreter = await Interpreter.fromAsset('assets/models/model_unquant.tflite');
    final labelsData = await rootBundle.loadString('assets/models/labels.txt');
    _labels = labelsData
        .split('\n')
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toList();
    setState(() {});
  }

  Future<void> _pickImage(ImageSource source) async {
    final pickedFile = await picker.pickImage(source: source);
    if (pickedFile == null) return;

    setState(() {
      _imageFile = File(pickedFile.path);
      _prediction = null;
      _predictedIndex = null;
    });

    final result = await _classifyImage(_imageFile!);
    setState(() {
      _prediction = result["label"];
      _predictedIndex = result["index"];
    });
  }

  Future<Map<String, dynamic>> _classifyImage(File imageFile) async {
    final bytes = await imageFile.readAsBytes();
    final img.Image? image = img.decodeImage(bytes);
    if (image == null) return {"label": "Invalid image", "index": -1};

    final resized = img.copyResize(
      image,
      width: image.width > image.height ? 224 : null,
      height: image.height >= image.width ? 224 : null,
      interpolation: img.Interpolation.average,
    );

    final paddedImage = img.Image(width: 224, height: 224, numChannels: 3);
    paddedImage.clear(img.ColorRgb8(0, 0, 0));

    final dx = ((224 - resized.width) / 2).round();
    final dy = ((224 - resized.height) / 2).round();

    img.compositeImage(paddedImage, resized, dstX: dx, dstY: dy);

    final input = List.generate(
        1,
        (_) => List.generate(
            224, (_) => List.generate(224, (_) => List<double>.filled(3, 0.0))));

    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final pixel = paddedImage.getPixel(x, y);
        final r = pixel.r / 255.0;
        final g = pixel.g / 255.0;
        final b = pixel.b / 255.0;

        input[0][y][x] = [r, g, b];
      }
    }

    final output = List.generate(1, (_) => List.filled(_labels.length, 0.0));
    _interpreter.run(input, output);

    final probs = output[0];
    final maxProb = probs.reduce((a, b) => a > b ? a : b);
    final maxIndex = probs.indexOf(maxProb);
    final confidence = (maxProb * 100).toStringAsFixed(2);

    return {
      "label": "${_labels[maxIndex]} ($confidence%)",
      "index": maxIndex,
    };
  }

  void _showPickerDialog() {
    showModalBottomSheet(
      context: context,
      builder: (_) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              leading: const Icon(Icons.photo_library),
              title: const Text('Photo Library'),
              onTap: () {
                _pickImage(ImageSource.gallery);
                Navigator.pop(context);
              },
            ),
            ListTile(
              leading: const Icon(Icons.camera_alt),
              title: const Text('Camera'),
              onTap: () {
                _pickImage(ImageSource.camera);
                Navigator.pop(context);
              },
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color.fromARGB(255, 233, 124, 239),
      appBar: AppBar(
        centerTitle: true,
        backgroundColor: const Color.fromARGB(255, 139, 59, 237),
        title: const Text(
          'Cake Flavor Classifier',
          style: TextStyle(color: Colors.white, fontSize: 22, fontWeight: FontWeight.bold),
        ),
      ),
      body: SingleChildScrollView(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            children: [
              ElevatedButton.icon(
                onPressed: _showPickerDialog,
                icon: const Icon(Icons.add_a_photo),
                label: const Text('Select Image'),
                style: ElevatedButton.styleFrom(
                  minimumSize: const Size.fromHeight(50),
                  backgroundColor: const Color.fromARGB(255, 237, 76, 205),
                  foregroundColor: Colors.white,
                ),
              ),
              const SizedBox(height: 20),

              // Display selected image
              if (_imageFile != null)
                Column(
                  children: [
                    const Text(
                      'Selected Image',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        color: Color(0xFF33691E),
                      ),
                    ),
                    const SizedBox(height: 10),
                    Card(
                      elevation: 4,
                      child: Image.file(
                        _imageFile!,
                        height: 250,
                        width: 250,
                        fit: BoxFit.contain,
                      ),
                    ),
                    const SizedBox(height: 20),
                  ],
                ),

              Text(
                _prediction != null ? 'Prediction: $_prediction' : 'Prediction: None',
                style: const TextStyle(
                  fontSize: 22,
                  fontWeight: FontWeight.bold,
                  color: Color.fromARGB(255, 85, 62, 221),
                ),
              ),
              const SizedBox(height: 20),

              const Text(
                'Classes & Examples',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.w600,
                  color: Color.fromARGB(255, 85, 62, 221),
                ),
              ),
              const SizedBox(height: 10),

              // Vertical list of classes with images starting from 1.jpg
              ListView.builder(
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                itemCount: _labels.length,
                itemBuilder: (context, index) {
                  return Container(
                    margin: const EdgeInsets.symmetric(vertical: 6),
                    decoration: BoxDecoration(
                      border: Border.all(
                        color: _predictedIndex == index ? Colors.red : Colors.transparent,
                        width: 3,
                      ),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: Card(
                      elevation: 3,
                      child: Padding(
                        padding: const EdgeInsets.all(8.0),
                        child: Row(
                          children: [
                            SizedBox(
                              width: 120,
                              height: 120,
                              child: Image.asset(
                                'assets/examples/${index + 1}.jpg',
                                fit: BoxFit.cover,
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Text(
                                _labels[index],
                                style: const TextStyle(
                                  fontSize: 18,
                                  fontWeight: FontWeight.w600,
                                  color: Color(0xFF33691E),
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  );
                },
              ),
            ],
          ),
        ),
      ),
    );
  }
}
