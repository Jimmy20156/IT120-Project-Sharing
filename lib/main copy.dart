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
        scaffoldBackgroundColor: const Color(0xFFA5D6A7), // Light earthy green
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
    _labels = labelsData.split('\n');
    setState(() {});
  }

  Future<void> _pickImage(ImageSource source) async {
    final pickedFile = await picker.pickImage(source: source);
    if (pickedFile == null) return;

    setState(() {
      _imageFile = File(pickedFile.path);
      _prediction = null;
    });

    final result = await _classifyImage(_imageFile!);
    setState(() {
      _prediction = result;
    });
  }

  Future<String> _classifyImage(File imageFile) async {
    final bytes = await imageFile.readAsBytes();
    final img.Image? image = img.decodeImage(bytes);
    if (image == null) return "Invalid image";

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
        224,
        (_) => List.generate(224, (_) => List<double>.filled(3, 0.0)),
      ),
    );

    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final pixel = paddedImage.getPixel(x, y);
        final r = pixel.r / 255.0;
        final g = pixel.g / 255.0;
        final b = pixel.b / 255.0;

        input[0][y][x] = [r, g, b];
      }
    }

    final output = List.generate(1, (_) => List.filled(10, 0.0));
    _interpreter.run(input, output);

    final probs = output[0];
    final maxProb = probs.reduce((a, b) => a > b ? a : b);
    final maxIndex = probs.indexOf(maxProb);
    final confidence = (maxProb * 100).toStringAsFixed(2);

    return "${_labels[maxIndex]} ($confidence%)";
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
      // Page background color
      backgroundColor: const Color(0xFFA5D6A7), // Light earthy green
      appBar: AppBar(
        centerTitle: true,
        backgroundColor: const Color(0xFF33691E), // Dark forest green
        title: const Text(
          'Farm Equipment Classifier',
          style: TextStyle(
            color: Colors.white, // Title text color
            fontSize: 22,
            fontWeight: FontWeight.bold,
          ),
        ),
      ),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              ElevatedButton.icon(
                onPressed: _showPickerDialog,
                icon: const Icon(Icons.add_a_photo),
                label: const Text('Select Image'),
                style: ElevatedButton.styleFrom(
                  minimumSize: const Size.fromHeight(50),
                  backgroundColor: const Color(0xFF33691E), // Match AppBar
                  foregroundColor: Colors.white, // Text/icon color
                ),
              ),
              const SizedBox(height: 20),

              _imageFile == null
                  ? const Text(
                      'No image selected',
                      style: TextStyle(fontSize: 18, color: Colors.black87),
                    )
                  : Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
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
                        if (_prediction != null)
                          Text(
                            'Prediction: $_prediction',
                            textAlign: TextAlign.center,
                            style: const TextStyle(
                              fontSize: 22,
                              fontWeight: FontWeight.bold,
                              color: Color(0xFF33691E), // Dark green text
                            ),
                          ),
                      ],
                    ),
            ],
          ),
        ),
      ),
    );
  }
}
